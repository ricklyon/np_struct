from __future__ import annotations

import numpy as np
import datetime as dt
from scipy import ndimage
from scipy import interpolate
from collections import OrderedDict
from copy import deepcopy as dcopy
import datetime
from typing import TYPE_CHECKING, Callable
from itertools import product
import warnings

from np_struct import utils

if TYPE_CHECKING:
    from matplotlib import axes

def datetime_idx_handler(v: datetime.datetime, coords: np.ndarray):
    """
    Index handler for datetime coords
    """
    # convert coords to timestamp.
    coords_ts = np.array([v.timestamp() for v in coords])

    # cast date selection coords to datetime, then get timestamp
    if isinstance(v, datetime.date):
        v_ts = dt.datetime(year=v.year, month=v.month, day=v.day).timestamp()
    # get timestamp from datetime selections
    elif isinstance(v, datetime.datetime):
        v_ts = v.timestamp()
    # if str, treat as UTC formatted string, use same format as is printed with the ldarray __str__ method.
    elif isinstance(v, str):
        v_ts = datetime.datetime.strptime(v, '%Y-%m-%dT%H:%M').timestamp()
    else:
        raise NotImplementedError(f"Unsupported datetime index: {type(v)}")

    # get index of the minimum distance to the indexing timestamp
    return np.argmin(np.abs(coords_ts - v_ts))


def float_idx_handler(v: float, coords: np.ndarray, precision: float):
    """
    Convert float type coord to standard index
    """
    # subtract start value from label values
    label_diff = np.abs(v - coords)

    # get minimum value and index from difference array
    lmin = np.min(label_diff)
    lmin_arg = np.argmin(label_diff)

    # raise Type error if no label exists within given precision
    if lmin > precision:
        raise IndexError(
            "Coordinate {} is outside precision given for dimension key ({}).".format(v, precision)
        )
    
    # set slice value to index of minimum value if within precision
    return lmin_arg


class Coords(OrderedDict):
    """ 
    Labeled dimension coordinates for ldarray. Conditions values to work as indices, but otherwise, same as 
    an Ordered Dictionary. 

    Accepts the "idx_precision" kwarg that will not be included in dictionary, 
    but can be optionally used to specify index precision for each dimension. Value of idx_precision is
    the maximum distance selections can be from the defined coordinates without an error being raised.
    Alternatively, the index precision can be set after the constructor is called with ``set_idx_precision()``
    
    Examples
    --------
    >>> coords = Coords(a=[1.2, 2.4, 3.1], b=[4,5,6], idx_precision=dict(a=1e-6))

    """

    def __init__(self, **kwargs):
        # Pop idx_precision from kwargs. Floating point indices default to 3 decimal precision.
        self.idx_precision = kwargs.pop('idx_precision', {})

        # initialize look up table for exact dimensional labels (integers)
        self.idx_label_lut = {}

        # dictionary of custom indexing handlers
        self.idx_handlers = kwargs.pop('idx_handlers', {})

        # Call OrderedDict __init__ to create dictionary of values, calls __setitem__ with each entry
        self._locked = False
        super().__init__(**kwargs)
        self._locked = True

            
    def set_precision(self, **kwargs):
        """ 
        Sets precision for coordinates. Accepts key value pairs where key is dimensional key
        and value is index precision. Precision value can be less or greater than 1, default precision is 1e-6.

        Precision is the maximum distance a index can be from a defined coordinate without an error being raised.

        Examples
        --------
        >>> coord = Coords(a=[1.2, 2.4, 3.1], b=[4,5,6])
        >>> coord.set_precision(b=1, a=1e-3)
        """

        # Update precisions only if the key already exists in idx_precision.
        # This ensures only floats have idx_precision specified.
        for k, v in kwargs.items():
            if k not in self.keys():
                raise ValueError(f"Unrecognized dimension: {k}.")
            
            self.idx_precision[k] = v

    def set_handler(self, **kwargs):
        """ 
        Sets a custom index handler for one (or multiple) dimension.

        Handlers must accept a single coordinate value, and a an array of all the coordinate values.
        Must return a standard integer index into the coordinate array.

        Examples
        --------
        >>> def ex_handler(coord, coordinates):
        ...     return np.argmin(np.abs(coordinates - coord))

        >>> coords = Coords(a=[1.2, 2.4, 3.1], b=[4,5,6])
        >>> coords.set_handler(b=ex_handler)
        """

        for k,v in kwargs.items():
            if k not in self.keys():
                raise ValueError(f"Unrecognized dimension: {k}")
            
            self.idx_handlers[k] = v

    @property
    def shape(self):
        """ 
        Shape of the ldarray that uses this coordinate map.
        """
        return tuple([len(v) for k,v in self.items()])
    
    def pop(self, key: str):
        # remove the key from the precision and handler dictionaries if it exists.
        self.idx_precision.pop(key, None)
        self.idx_handlers.pop(key, None)
        super().pop(key)
    
    def index(self, key: str) -> tuple:
        """ 
        Returns the axis (dimension) index that 'key' has in the ldarray.
        """
        return list(self.keys()).index(key)

    def rename(self, **kwargs):
        """
        Returns a new object with renamed keys. Does not edit in place.
        """

        # maintain order of dimensions
        dims = list(self.keys())
        values = list(self.values())

        idx_handlers = dcopy(self.idx_handlers)
        idx_precision = dcopy(self.idx_precision)
        
        for k, v in kwargs.items():
            # these indexing dictionaries do not need be ordered.
            if k in self.idx_handlers.keys():
                idx_handlers[v] = idx_handlers.pop(k)
            if k in self.idx_precision.keys():
                idx_precision[v] = idx_precision.pop(k)

            # but the order in the main coord dictionary does matter
            dims[dims.index(k)] = v

        return Coords(
            **{k: v for (k, v) in zip(dims, values)}, 
            idx_handlers=idx_handlers, 
            idx_precision=idx_precision
        )

    def lock(self):
        """
        Prevent coordinate lengths or dtypes from being modified
        """

        self._locked = True

    def unlock(self):
        """
        Allow modifications to coordinate lengths or dtypes
        """

        self._locked = False

    def __setitem__(self, k, v):
        """ add or update values in the dictionary """
    
        # cast as list
        v = [v] if isinstance(v, (str, int, float)) else v
        v_1d = np.atleast_1d(v)

        f64 = np.dtype(np.float64)
        f32 = np.dtype(np.float32)

        if self._locked:
            # if key already exists, check dtype and length are the same
            if k in self.keys():
                expected_dtype = self[k].dtype
                expected_len = len(self[k])
                if len(v_1d) != expected_len:
                    raise ValueError(f"Cannot change coordinate length. Expected {expected_len}, got {len(v_1d)}.")

                if v_1d.dtype != expected_dtype:
                    raise ValueError(f"Cannot change coordinate dtype. Expected {expected_dtype}, got {v_1d.dtype}.")

        # Provide default values for index precision if the values are floats
        if v_1d.dtype in [f64, f32]:
            # add entry to the index precision for this dimension if it doesn't exist 
            if k not in self.idx_precision.keys():
                if len(v_1d) == 1:
                    self.idx_precision[k] = 1e-10
                else:
                    self.idx_precision[k] = np.abs(np.average(np.diff(v_1d)))

        elif isinstance(v_1d[0], (datetime.datetime, datetime.date)):
            # cast dates (only day/month/year) to more general datetime objects
            if isinstance(v_1d[0], datetime.date):
                v_1d = np.array([dt.datetime(year=d.year, month=d.month, day=d.day) for d in v])

            if k not in self.keys():
                # use index handler for datetime objects
                self.idx_handlers[k] = datetime_idx_handler

        else:
            # add to lookup table
            self.idx_label_lut[k] = {vv:i for i,vv in enumerate(v_1d)}
        
        super().__setitem__(k, v_1d)

    def __str__(self):
        # breaks out each key-value pair into it's own line for easier reading 
        s = '{\n'
        for k,v in self.items():
            s += k + ': ' + v.__repr__() + '\n'
        return s+ '}'


    def __repr__(self):
        return self.__str__()


class Attrs(OrderedDict):
    """ 
    Attribute dictionary

    """

    def __init__(self, **kwargs):
        super().__init__(**{k: dcopy(v) for k, v in kwargs.items()})


    def __setitem__(self, k, v):
        super().__setitem__(k, dcopy(v))
    

    def __str__(self):
        # breaks out each key-value pair into it's own line for easier reading 
        s = '{\n'
        for k,v in self.items():
            s += k + ': ' + v.__repr__() + '\n'
        return s+ '}'


    def __repr__(self):
        return self.__str__()



class ldarray(np.ndarray):
    """ 
    Labeled numpy array. Arrays behave exactly the same as standard numpy arrays but supports indexing with coordinates.

    Math operations that change the coordinates or array shape (i.e. sum or transpose) silently revert the labeled array 
    to a standard numpy array without coordinates.

    Real or complex-valued arrays can be saved with the normal ``np.save()`` function, and
    loaded with ``ldarray.load()``.

    Examples
    --------

    >>> coords = dict(a=[1,2], b=['data1', 'data2', 'data3'])
    >>> ld = ldarray([[10, 11, 12],[13, 14, 15]], coords=coords, dtype=np.float64)
    >>> ld
    ldarray([[10, 11, 12],
             [13, 14, 15]])
    Coordinates: (2, 3)
      a: [1 2]
      b: ['data1' 'data2' 'data3']

    Normal indexing works the same with standard numpy arrays,

    >>> ld[:, 2]
    ldarray([12, 15])
    Coordinates: (2,)
      a: [1 2]

    Including advanced indexing with other numpy arrays,

    >>> ld[:, np.array([0, 2])]
    ldarray([[10, 12],
             [13, 15]])
    Coordinates: (2, 2)
      a: [1 2]
      b: ['data1' 'data3']

    Values can be selected or set by coordinate,

    >>> ld.sel(b="data1")
    ldarray([10, 13])
    Coordinates: (2,)
        a: [1 2]

    >>> ld[dict(a=2)] = [1, 2, 3]
    >>> ld
    ldarray([[10, 11, 12],
            [ 1,  2,  3]])
    Coordinates: (2, 3)
    a: [1 2]
    b: ['data1' 'data2' 'data3']

    Coordinate indexing can be done with slices, endpoint is inclusive,

    >>> ld.sel(b=slice('data2', 'data3'))
    ldarray([[11, 12],
            [14, 15]])
    Coordinates: (2, 2)
      a: [1 2]
      b: ['data2' 'data3']

    The coordinates will be dropped if the shape is changed by a math operation. In this case the user is responsible
    for casting the array back into a ldarray if needed. 
    >>> ld.sum(axis=0)
    array([23, 25, 27])

    >>> ld.T
    ldarray([[10,  1],
             [11,  2],
             [12,  3]])
      
    Indexing tolerance can be set on a per-dimension basis, 

    >>> coords = dict(a=[1.2, 2.4, 3.1], b=[4,5])
    >>> ld2 = ldarray([[10, 11],[12, 13],[14, 15]], coords=coords, dtype=np.float64, idx_precision=dict(a=1e-2))

    >>> # this will raise an error because the selection is further than 1e-2 away from any coordinate value
    >>> ld2[dict(a=1.21)]

    >>> # but this will work
    >>> ld2[dict(a=1.201)]


    """
    if TYPE_CHECKING:
        coords: dict
        attrs: dict

    def __new__(cls, data=None, coords=None, attrs= dict(), dtype=None):

        # if coords is not provided, attempt to use coords from data
        if coords is None and isinstance(data, ldarray):
            coords = data.coords

        # cast coords as a OrderedDictionary type
        if coords is not None and not isinstance(coords, Coords):
            coords = Coords(**coords)
            
        # create 0 filled array if no data is given in the constructor
        if data is None:
            if coords is None:
                raise ValueError("Coords must be provided.")
            
            obj = np.zeros(coords.shape, dtype=dtype).view(cls)

        # cast input data to ldarray type
        else:             
            obj = np.asarray(data)
            
            if dtype is not None:
                obj = obj.astype(dtype)
                
            obj = obj.view(cls)

            # If dim is not compatible with the data shape return a standard numpy array
            if (coords is not None) and (not utils.check_shapes(obj.shape, coords.shape)):
                raise ValueError(
                    "Coordinates of shape {} are not compatible with data of shape {}.".format(coords.shape, obj.shape)
                )

        # copy coords and assign as member variable
        setattr(obj, "coords", coords)
        # add attributes as member variable
        setattr(obj, "attrs", Attrs(**attrs))

        return obj


    @property
    def T(self):
        obj = super().T

        if self.coords is not None:
            # flip the coord dimensions
            new_coords = Coords(**{k: dcopy(self.coords[k]) for k in list(self.coords.keys())[::-1]})
            obj.coords = new_coords

        return obj

    def rename(self, **kwargs) -> ldarray:
        """
        Returns a new object with renamed coordinate keys
        """

        obj = dcopy(self)
        obj.coords = self.coords.rename(**kwargs)
        return obj
    
    def __array_function__(self, func, types, args, kwargs):

        # convert dimension labels in axis or axes argument to integer indices
        axis = None
        for k in ["axis", "axes"]:
            if k in kwargs.keys() and self.coords:
                # cast single values as list
                is_scalar = not isinstance(kwargs[k], (tuple, list, np.ndarray))
                axis_d = [kwargs[k]] if is_scalar else kwargs[k]
                # convert str axis to integer
                axis_v = [self.coords.index(a) if isinstance(a, str) else a for a in axis_d]
                # replace axis kwarg value with the integer values
                axis = tuple(axis_v)
                kwargs[k] = axis_v[0] if is_scalar else axis

        obj = super().__array_function__(func, types, args, kwargs)

        # recast as ldarray if return type is ndarray
        if isinstance(obj, np.ndarray) and not isinstance(obj, ldarray) and utils.check_shapes(obj.shape, self.shape):
            obj = ldarray(obj, coords=self.coords, attrs=self.attrs)

        # remove axis from coords if it was indexed out by np.sum, np.average, etc...
        elif isinstance(obj, np.ndarray) and axis is not None and len(obj.shape) == (len(self.shape) - len(axis)):
            # remove keys from coords that match the axis placement
            coords = dict(**self.coords)
            keys = tuple(self.coords.keys())
            [coords.pop(keys[i]) for i in axis]
            # recast as labeled array
            obj = ldarray(obj, coords=coords, attrs=self.attrs)

        # invalidate coords for functions capable of leaving the shape intact but permuting the axis
        # order. transpose is subclassed separately and not included here.
        if hasattr(obj, "coords") and func in [np.swapaxes, np.moveaxis, np.rollaxis]:
            obj.coords = None

        return obj
    
    def __array_finalize__(self, obj):
        
        # required method of subclasses of numpy. Sets unique member variables of new instances
        # if called from __new__, obj will be none. Skip this method and let __new__ handle the coordinate assignments
        if obj is None: 
            return

        # array finalize is called when array is cast to a new type, indexed, or whenever a new array with a different
        # shape is created (i.e. transpose). By default, drop the coordinates which are most likely out of date now.
        # Coordinates will be added back by lower level functions if the shape stayed the same.
        if isinstance(obj, ldarray) and getattr(obj, "coords", None) and utils.check_shapes(self.shape, obj.coords.shape):
            self.coords = dcopy(obj.coords)
            self.attrs = dcopy(obj.attrs)
        else:
            self.coords = None


    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):

        inputs = list(inputs)
        result_coords = {}
        invalid_coords = False

        # expand dimensions if all inputs are ldarrays with coords
        if all([isinstance(a, ldarray) and getattr(a, "coords", None) for a in inputs]):
            
            # get all dimension names of the resulting data
            dims = []
            for a in inputs:
                [dims.append(d) for d in a.coords.keys() if d not in dims]

            # validate all coordinates of the resulting data match
            result_coords = {}
            for k in dims:
                for a in inputs:
                    if k not in a.coords.keys():
                        continue
                    # add new coordinates from the inputs to the result coords
                    if k not in result_coords.keys():
                        result_coords[k] = a.coords[k]
                    # if coords already exist, check that all the coords match between the the two
                    # input arrays, up to the indexing tolerance. If they are different, allow the ufunc
                    # to continue but drop the coords.
                    else:
                        if k in a.coords.idx_precision.keys():
                            if np.max(np.abs(result_coords[k] - a.coords[k])) > a.coords.idx_precision[k]:
                                result_coords = {}
                                invalid_coords = True
                                break
                        # if coordinates are str or other type, check strict equality
                        else:
                            if not np.all(result_coords[k] == a.coords[k]):
                                result_coords = {}
                                invalid_coords = True
                                break

            # transpose each input so the dim order is the same, and expand missing dimensions
            if len(result_coords):
                a = inputs[0]
                for i, a in enumerate(inputs):
                    if (tuple(a.coords.keys()) != dims):
                        # transpose the dimensions in the order they show up in dims
                        a = a.transpose([d for d in dims if d in a.coords.keys()])
                        # expand missing dimensions
                        dim_b_list = tuple([slice(None) if d in a.coords.keys() else None for d in dims])
                        inputs[i] = a[dim_b_list]

        # Drop the coordinates for input and output arrays, and revert to a standard numpy array for math functions, 
        # this avoids overhead for ldarray indexing during math operations. 
        args = []
        for input_ in inputs:
            if isinstance(input_, ldarray):
                args.append(input_.view(np.ndarray))
            else:
                args.append(input_)

        outputs = out
        if outputs:
            out_args = []
            for output in outputs:
                if isinstance(output, ldarray):
                    out_args.append(output.view(np.ndarray))
                else:
                    out_args.append(output)
            kwargs['out'] = tuple(out_args)

        results = super().__array_ufunc__(ufunc, method, *args, **kwargs)

        if not isinstance(results, (np.ndarray, ldarray)):
            pass

        elif invalid_coords:
            results = results.view(np.ndarray)

        # if the shapes of the inputs were expanded, restore the full expanded coordinates if the shape
        # is still consistent.
        elif len(result_coords) and utils.check_shapes(results.shape, Coords(**result_coords).shape):
            results = ldarray(results, coords=result_coords, attrs=self.attrs)

        # if the shape is the same after the math operation, restore the coordinates
        elif self.coords and utils.check_shapes(results.shape, self.coords.shape):
            results = results.view(ldarray)
            results.coords = dcopy(self.coords)
            results.attrs = dcopy(self.attrs)

        else:
            results = results.view(np.ndarray)

        return results
    
    def __getattribute__(self, key):

        try:
            return super().__getattribute__(key)

        # return coordinate or attribute values if there are no conflicting member variables
        except AttributeError as e:

            if key == "coords":
                return None
            elif key == "attrs":
                return dict()
            elif self.coords and key in self.coords.keys():
                return dcopy(self.coords[key])
            elif self.attrs and key in self.attrs.keys():
                return dcopy(self.attrs[key])
            else:
                raise e
            
    def __copy__(self):
        obj = super().__copy__()
        obj.coords = dcopy(self.coords)
        return obj


    def __deepcopy__(self, memo):
        return self.__copy__()


    def sel(self, **keys):
        return self[keys]


    def __getitem__(self, key):
        # called whenever array is indexed
        
        # if coords were dropped, use the normal ndarray __getitem__, dictionary coordinates will raise an error here
        if self.coords is None:

            # raise an error if key is a dictionary
            if isinstance(key, dict):
                raise IndexError(f"Unable to use dictionary {key} to index an array without coords.")
            
            return super().__getitem__(key)

        # if index is a dictionary, use the dimension labels to index
        if isinstance(key, dict):
            # get standard numpy indices, will be a tuple of slices of length equal to the
            # number of dimensions.
            idx = self._coord2idx(key)

            # index object with this __getitem__ method. Not recursive because the index value
            # is no longer a dictionary.
            obj = self[idx]

            return obj

        # index is a standard index of slices or integers so pass key to the numpy indexing routine.
        # this object will have the coords set to None by __array_finalize___
        obj = super(ldarray, self).__getitem__(key)

        # Cast index key as a tuple if it's a single value
        nkey = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        
        # use coords from advanced index
        labeled_idx = [k for k in nkey if isinstance(k, ldarray) and utils.check_shapes(k.shape, obj.shape)]
        if len(labeled_idx):
            obj.coords = dcopy(labeled_idx[0].coords)
            return obj

        # shape length can be greater after indexing if np.newaxis was used. In this case just
        # return a standard numpy array and make the user responsible for adding dimensional labels.
        if len(obj.shape) > len(self.shape):
            return obj.view(np.ndarray)

        # obj could be a single value. In this case the object is not a numpy array and has no coordinates, 
        # just return the object
        if not len(obj.shape):
            return obj

        # the coords of obj have been dropped by array_finalize, start with the coords of the un-indexed object 
        ncoords = dcopy(self.coords)
        ncoords.unlock()

        # At this point, we need to index the dimension dictionary so it matches the obj data,
        # and remove axis that were indexed out completely.
        try:

            # Initialize list of indices for each dimension that will be used to index the label arrays in dim. 
            # Length is the original array shape length so it matches ndim.
            idx = [slice(None,None) for i in range(len(self.shape))]

            # step through index keys and update idx with the appropriate keys.
            # Keys are always in order of the array dimensions, but axis can be skipped with the Ellipsis operator.
            idx_i = 0 
            for ii, k in enumerate(nkey):
                # jump the current index (idx_i) ahead if there is an Ellipsis.
                if isinstance(k, type(Ellipsis)):
                    # key after an Ellipsis indexes the dimension starting from the end of the key list
                    idx_i = len(idx) - (len(nkey) - idx_i) 

                else:
                    # update idx with the key, if no key is given for a axis it defaults to ':'
                    idx[idx_i] = k

                idx_i += 1

            # use idx to index each array of dimension labels in ndim
            for i, (k,v) in enumerate(self.coords.items()):
                # numpy removes the dimension if indexed with a integer, so remove it from the dimension label dictionary.
                if isinstance(idx[i], (int, np.integer)):
                    ncoords.pop(k)

                else:
                    # reduce the label array for the current axis to match the indexed numpy array.
                    # idx has a value for every dimension so we can use i to get the correct index key
                    ncoords[k] = np.array(v)[idx[i]].squeeze()

            # revert to standard numpy array if we weren't able to keep coords consistent with the numpy array data.
            # This commonly happens with advanced indexing (or pair-wise indexing)
            if not utils.check_shapes(obj.shape, ncoords.shape):
                return obj.view(np.ndarray)

            # if dim and the obj shape match, update the dim member of the indexed obj and return
            ncoords.lock()
            obj.coords = ncoords
            obj.attrs = dcopy(self.attrs)
            return obj
            
        # if the coords were unable to be indexed, clear the coords and return a unlabeled numpy array.
        except Exception as e:
            # warnings.warn(f"Coordinates dropped due to exception: {e}", category=UserWarning)
            obj.coords = None
            return obj


    def __setitem__(self, key, value):
        # __setitem__ cannot change the array shape, so we don't need to modify the coordinates. This is only 
        # overloaded to support dictionary indices.
        
        # if the index key is not a dictionary, use the numpy __setitem__
        if not isinstance(key, dict):
            super().__setitem__(key, value)

        # if key is dictionary, convert to standard indices with _coord2idx and set value
        else:
            idx = self._coord2idx(key)
            # call __setitem__ again, but this time with a standard index
            self[idx] = value
        

    def squeeze(self, *args) -> ldarray:
        """ Same as numpy.squeeze but also removes the axis labels
        """
        # build full idx key of all the dimensions
        idx = [slice(None) for i in range(len(self.shape))]

        # allow all dimensions to be removed if args is not provided
        squeeze_dims = tuple(self.coords.keys()) if not len(args) else args
        squeeze_idx = [list(self.coords.keys()).index(d) for d in squeeze_dims]

        for i, s in enumerate(self.shape):
            # if axis length is 1, replace index key with an integer index. numpy will remove 
            # the axis and the __getitem__ routine will remove the indexed out axis label
            if s <= 1 and i in squeeze_idx:
                idx[i] = 0

        # call __getitem__ and return
        return self[tuple(idx)]


    def __str__(self):
        
        LEN_THRESHOLD = 7
        MAX_N_ATTRS = 7
        MAX_LEN_ATTRS = 30

        s = super().__repr__()

        if self.coords is None:
            return s

        # append coordinates to numpy output
        s+='\nCoordinates: ' + str(self.shape)
        for k, v in self.coords.items():

            if isinstance(v[0], datetime.datetime):
                v = np.array(v).astype('datetime64[m]')
            if isinstance(v, np.ndarray):
                v_str = np.array2string(v, threshold=LEN_THRESHOLD, suppress_small=True, edgeitems=2, prefix="  ")
            else:
                # abbreviate long coordinate lists
                if len(v) > LEN_THRESHOLD:
                    v_start = v[:int(LEN_THRESHOLD / 2)]
                    v_end = v[-int(LEN_THRESHOLD / 2):]
                    v_str = str(v_start)[:-1] + ", ... " + str(v_end)[1:]
                else:
                    v_str = str(v)

            s+='\n  '+k + ': '+ v_str

        # append attributes if any
        if len(getattr(self, "attrs", dict())):
            s += "\nAttributes: "

            for k, v in tuple(self.attrs.items())[:MAX_N_ATTRS]:
                v = str(v)
                v = v.replace("\n", "\\n").replace("\r", "\\r")
                v = v[:MAX_LEN_ATTRS] + "..." if len(v) > MAX_LEN_ATTRS else v
                # remove newline characters before printing
                s += f"\n  {k}: {v}"

            if len(self.attrs) > MAX_N_ATTRS:
                s += "\n  ... \n"
                
        return s + '\n'

    def __repr__(self):
        return str(self)
    

    def _coord2idx(self, dct_idx: dict):
        """ 
        Converts dictionary indices to standard numpy indices.
        """

        # Start with list of slices that index the full range of each dimension. The slices will be updated with the
        # bounds given in the dictionary index
        np_index = [slice(None, None) for i in range(len(self.shape))]
        dim_keys = list(self.coords.keys())
        
        for k, v in dct_idx.items():
            # Return a type error if the dictionary has a key that is not tracked in the dimensional dictionary.
            if k not in dim_keys:
                raise TypeError('Invalid index key: {}'.format(k))

            # get the index of the current dimension key in the array shape. dim_keys is the keys from an
            # Ordered Dictionary so the order will hold.
            np_i = dim_keys.index(k)

            # get values of the dimension labels. This is a 1D numpy array where each value is unique
            coords_k = self.coords[k]

            # get coordinate to index function for the coordinate type
            handler_kwargs = dict()
            if k in self.coords.idx_label_lut.keys():
                lut = self.coords.idx_label_lut[k]
                # convert coord index to string type if the lut keys are string (allow "1" to be 
                # selected with 1)
                is_str_type = isinstance(list(lut.keys())[0], str)
                handler = lambda x, *args, **kwargs: lut[str(x) if is_str_type else x]

            # check if this dimension has a custom handler defined
            elif k in self.coords.idx_handlers.keys():
                # get handler from dictionary
                handler = self.coords.idx_handlers[k]

            elif k in self.coords.idx_precision.keys():
                handler = float_idx_handler
                handler_kwargs["precision"] = self.coords.idx_precision[k]

            else:
                raise ValueError(f"Coordinate type not recognized for dimension {k}")

            # convert coordinate to standard index
            if isinstance(v, (list, tuple, np.ndarray)):
                v = np.atleast_1d(v)
                # get standard indices for each value in list
                np_index[np_i] = np.reshape([handler(vv, coords_k, **handler_kwargs) for vv in v.flatten()], v.shape)
                # recast as labeled array
                if isinstance(v, ldarray):
                    np_index[np_i] = ldarray(np_index[np_i], v.coords)
                # cast single valued arrays as slices, this preserves the dimension
                if np_index[np_i].size == 1:
                    idx_v = np_index[np_i].item()
                    np_index[np_i] = slice(idx_v, idx_v+1)

            elif isinstance(v, slice):
                # call handler for each start, stop and step value
                s_start, s_stop = [handler(vv, coords_k, **handler_kwargs) if vv is not None else None for vv in [v.start, v.stop]]
                s_stop = s_stop + 1 if s_stop is not None else s_stop

                # populate numpy index with slice of standard indices
                np_index[np_i] = slice(s_start, s_stop, v.step)
            else:
                # if indexed with single value
                np_index[np_i] = int(handler(v, coords_k, **handler_kwargs))

        # if more than one index is a list or array, numpy does pair-wise indexing. Otherwise, we can return the 
        # indices as is.
        # shape of each index
        is_idx_2d = [len(idx.shape) > 1 if isinstance(idx, (np.ndarray)) else False for idx in np_index]
        is_idx_vector = [len(idx) > 1 if isinstance(idx, (list, tuple, np.ndarray)) else False for idx in np_index]

        if np.any(is_idx_2d):
            # create advanced pairwise indices (or advanced indices). Every index is an array of the same shape,
            # or will be broadcast together so they are the same shape. The indexing arrays must be labeled
            # and have all the dimensions present, minus the dimension it is selecting.

            # get the first 2D matrix index
            idx_2d = np_index[is_idx_2d.index(1)]
            result_shape = idx_2d.shape

            # check that it is labeled
            if not isinstance(idx_2d, ldarray):
                raise ValueError("Matrix indices must be labeled numpy arrays with all dimensions present.")

            for i, idx in enumerate(np_index):

                # create matrix indices for dimensions left with full slices (:)
                if isinstance(np_index[i], slice):

                    key = dim_keys[i]
    
                    start = 0 if idx.step is None else idx.start
                    stop = self.shape[i] if idx.stop is None else idx.stop + 1
                    step = 1 if idx.step is None else idx.step

                    idx_b = [None] * len(result_shape)
                    # place of index in the result array
                    result_place = list(idx_2d.coords.keys()).index(key)
                    idx_b[result_place] = slice(None)
                    # add extra dimensions
                    np_index[i] = np.array(np.arange(start, stop, step))[tuple(idx_b)] 

            # return a meshgrid of index values, the resulting array when this index is used will have the same
            # shape as each array in the axis positions. np.ix_ doesn't perform a full meshgrid broadcast, but ensures
            # the shapes are compatible. 
            return tuple([np.broadcast_to(m, result_shape) for m in np_index])

        # if more than one index is a vector, advanced indexing is used. Broadcast the indices together.
        elif np.count_nonzero(is_idx_vector) > 1:

            for i, idx in enumerate(np_index):
                # convert slice indices to a range of indices
                if isinstance(np_index[i], slice):

                    start = 0 if idx.step is None else idx.start
                    stop = self.shape[i] if idx.stop is None else idx.stop + 1
                    step = 1 if idx.step is None else idx.step

                    np_index[i] = np.arange(start, stop, step)

                else:
                    np_index[i] = np.atleast_1d(idx)

            return np.ix_(*np_index)

        else:
            return tuple(np_index)


    def expand(self, **kwargs) -> ldarray:
        """
        Add new dimension with coordinates. Data will be broadcasted across the new dimensions.
        """

        new_coords = dict(**self.coords, **kwargs)
        new_shape = self.shape + tuple(len(np.atleast_1d(v)) for v in kwargs.values())

        dim_b = (Ellipsis,) + tuple([None] * len(kwargs))
        new_data = np.broadcast_to(self[dim_b], new_shape).copy()

        return ldarray(new_data, coords=new_coords, attrs=self.attrs)


    def save(self, filepath: str):
        """
        Save to disk in numpy structured array format (.npy).

        Parameters
        ----------
        filepath : str | Path
            filepath of .npy file
        """

        if self.coords is None:
            return np.save(filepath, self)
        
        # initialize value and dtype of structured array
        coords_dtype = []
        coords_value = []

        attrs_dtype = []
        attrs_value = []

        # build dtype and value from dimension labels
        # dtype for a structured array is a tuple in the format (name, dtype, shape)
        for k, v in self.coords.items():
            v = np.atleast_1d(v)
            coords_value.append(v)
            coords_dtype.append((k, v.dtype, v.shape))

        # build attributes
        for k, v in self.attrs.items():
            v = np.atleast_1d(v)

            attrs_dtype.append((k, v.dtype, v.shape))
            attrs_value.append(v)

        value = [self, tuple(coords_value), tuple(attrs_value)]
        dtype = [('data', self.dtype, self.shape), ('coords', coords_dtype, (1,)), ('attrs', attrs_dtype, (1,))]
        
        # create structured array
        structure = np.array([tuple(value)], dtype=dtype)

        # save to file
        np.save(filepath, structure)

    def interpolate(
        self, 
        order: int = 3,
        output: np.ndarray = None,
        mode: str = "constant",
        cval: float = 0,
        prefilter: bool = True,
        dtype: np.dtype = None,
        precision: int = 6,
        flat: bool = False,
        **coords, 
    ) -> ldarray:
        """
        Interpolate data at the given coordinates. String value coordinates are not interpolated and must 
        be included in the data coordinates. See scipy.ndimage.map_coordinates().

        Parameters
        ----------
        output : array_like, optional
            The array in which to place the output. By default an array of the same dtype as input will be created.
        order : int, default: 3
            The order of the spline interpolation, default is 3. The order has to be in the range 0-5.
        mode : {"reflect", "grid-mirror", "constant", "grid-constant", "nearest", "mirror", "grid-wrap", "wrap"}
            The mode parameter determines how the input array is extended beyond its boundaries. Default is "constant".
        cval : float, default: 0.0
            Value to fill past edges of input if mode is "constant". Default is 0.0.
        prefilter : bool, default: True
            Determines if the input array is prefiltered with spline_filter before interpolation. 
        dtype : np.dtype, optional
            The dtype of the returned array. By default, the dtype is the same as the input array, which may lead to 
            unexpected results if interpolating an integer array. 
        precision : int, optional
            decimal precision of interpolation, default is 6 decimal places.
        flat : bool, default: False
            flattens all coords into a pairwise interpolation if True. Default is False, which creates 
            a grid interpolation across all coords.
        **coords
            coordinate values to interpolate at. Each value is typically a 1D vector of coordinate values, but
            multi-dimensional arrays are also supported if they are provided as an ldarray. The interpolated
            data array will inherit the ldarray coordinates. See example below.

        Examples
        --------

        >>> from np_struct import ldarray
        >>> import numpy as np
        >>> np.set_printoptions(suppress=True)

        >>> coords = dict(a=[1, 2], b=['data1', 'data2', 'data3'])
        >>> ld = ldarray([[10, 8, 6], [0, 2, 4]], coords=coords)
        >>> ld
        ldarray([[10.,  8.,  6.],
                [ 0.,  2.,  4.]])
        Coordinates: (2, 3)
        a: [1 2]
        b: ['data1' 'data2' 'data3']

        >>> ld.interpolate(a = [1.5, 2], dtype=np.float64)
        ldarray([[ 5.,  5.,  5.],
                [-0.,  2.,  4.]])
        Coordinates: (2, 3)
        a: [1.5 2. ]
        b: ['data1' 'data2' 'data3']

        Interpolation coordinates can be multi-dimensional.

        >>> a_int = ldarray(np.ones((2, 2)), coords=dict(x=[0, 1], y=[0, 1]))
        >>> ld.interpolate(a = a_int)
        ldarray([[[10, 10],
                [10, 10]],

                [[ 8,  8],
                [ 8,  8]],

                [[ 6,  6],
                [ 6,  6]]])
        Coordinates: (3, 2, 2)
        b: ['data1' 'data2' 'data3']
        x: [0 1]
        y: [0 1]

        Returns
        -------
        ldarray

        """

        # set any nan values to 0
        data = np.nan_to_num(self)
        
        coords = {k: np.atleast_1d(v) for k, v in coords.items()}
        v0 = list(coords.values())[0]

        if flat:
            if not np.all([len(v) == len(v0) for v in coords.values()]):
                raise ValueError("All pair-wise interpolation coords must be equal length.")
            
        # coordinate keys that are specified as meshgrids
        mg_keys = [k for k in self.coords.keys() if k in coords.keys() and len(coords[k].shape) > 1]
        # dimension indices for all coordinates that are single vectors and not meshgrids
        vector_idx = [i for i, k in enumerate(self.coords.keys()) if k not in mg_keys]
        # dimensions that do not have interp coords
        missing_idx = [i for i, k in enumerate(self.coords.keys()) if k not in coords.keys()]

        # check that all meshgrid indices have the same shape
        if len(mg_keys):
            m0 = coords[mg_keys[0]]
            if not all([coords[k].shape == m0.shape for k in mg_keys]):
                raise ValueError("All meshgrid indices must be the same shape.")

            # all meshgrids must be labeled with the same coordinates
            if not isinstance(m0, ldarray):
                raise ValueError("Meshgrid indices must labeled arrays with identical coordinates.")

        # Start with list of slices that index the full range of each dimension. 
        # dimensions that are not included in coords will be left as a full vector of all indices in
        # the dimension.
        interp_index = [np.arange(0, self.shape[i]) for i in range(len(self.shape))]
        dim_keys = list(self.coords.keys())

        # convert coordinate values back to numpy indices. map_coordinates accepts floating point values
        # between indices, so these will be interpolated if the coordinate type allows it.
        for k, v in coords.items():
            # Return a type error if the dictionary has a key that is not tracked in the dimensional dictionary.
            if k not in dim_keys:
                raise TypeError('Invalid index key: {}'.format(k))

            # get the index of the current dimension key in the array shape. 
            np_i = dim_keys.index(k)
            # get values of the dimension labels. This is a 1D numpy array where each value is unique
            coords_k = self.coords[k]

            # check if this dimension has a custom handler defined
            if k in self.coords.idx_handlers.keys():
                # get handler from dictionary
                handler = self.coords.idx_handlers[k]
                interp_index[np_i] = [handler(vv, coords_k) for vv in v]

            # can't interpolate string coordinates, use nearest value
            elif isinstance(v[0], str):
                interp_index[np_i] = [self.coords.idx_label_lut[k][vv] for vv in v]

            # get the floating point "index" by interpolation for each coordinate value.
            else:
                coord_interp = interpolate.interp1d(
                    coords_k, np.arange(0, self.shape[np_i]), assume_sorted=False, kind="linear"
                )
                interp_index[np_i] = coord_interp(np.around(v, decimals=precision))

        # map_coordinates work similarly as numpy advanced indexing, where the index for each dimension can
        # be an matrix. The matrices must all be the same shape, so broadcast the matrices/vectors in interp_index
        # across each other. The number of interpolated dimensions does not need to be the same as the array dimensions.
        interp_index_b = [None] * self.ndim

        if flat:
            # interpolated shape is the shape of the dimensions that are not in the interp coordinates, 
            # plus the flat interpolated vector.
            interp_shape = [len(v) for k, v in self.coords.items() if k not in coords.keys()] + [len(v0)]


        else:
            # interpolated shape is the length of each data coordinates that are given as vectors (or not included),
            # followed by the meshgrid shape. 

            interp_shape = tuple(
                [self.shape[i] if dim_keys[i] not in coords.keys() else len(coords[dim_keys[i]]) for i in vector_idx]
            )
            if len(mg_keys):
                interp_shape += m0.shape

        v_i = 0
        for i in range(self.ndim):

            # for vector indices, add dimensions for all the other dimensions
            if (flat and i in missing_idx) or (not flat and i in vector_idx):
                # select current dimension in the interpolated shape by adding a ":" in the dimension list.
                # the vector indices are stacked at the front of the interpolated shape, regardless of where
                # they appear in the array dimensions (use v_i instead of i to select dimension)
                idx_b = [None] * len(interp_shape)
                idx_b[v_i] = slice(None)
                # add extra dimensions
                interp_index_b[i] = np.array(interp_index[i])[tuple(idx_b)] 
                v_i += 1
                
            # for meshgrid indices or flattened dimensions, add extra dimensions for the vector dimensions 
            # at the beginning of the array.
            else:
                interp_index_b[i] = interp_index[i][tuple([None] * v_i)] if v_i else interp_index[i]


        # map_coordinates doesn't broadcast the indices like numpy does for advanced indexing. Broadcast 
        # index array to the same shape for each dimension.
        map_idx = [np.broadcast_to(m, interp_shape) for m in interp_index_b]

        if dtype is None:
            dtype = self.dtype

        data_interp = ndimage.map_coordinates(
            data.astype(dtype), map_idx, output=output, order=order, mode=mode, cval=cval, prefilter=prefilter
        )

        data_coords = {}
        attrs = dict()
        # add coordinates from vector indices
        for i, k in enumerate(self.coords.keys()):
            if (flat and i in missing_idx) or (not flat and i in vector_idx):
                # pass coordinates through that were not in the interpolation
                if k not in coords:
                    data_coords[k] = self.coords[k]
                # if the interpolation vector is labeled, pass the labels to the interpolated data coords
                elif isinstance(coords[k], ldarray):
                    nk, nv = list(coords[k].coords.items())[0]
                    data_coords[nk] = nv
                else:
                    data_coords[k] = coords[k]

        # add the coordinates from the meshgrid
        if len(mg_keys):
            data_coords.update(m0.coords)

        # add the coordinates for the flattened dimensions
        if flat:
            flat_key = "".join(coords.keys())
            data_coords[flat_key] = np.arange(len(v0))
            attrs = {k: v for k, v in coords.items()}

        return ldarray(
            data_interp, coords=data_coords, attrs=attrs
        )


    def interpolate_from_flat(self, flat: bool = False, **coords) -> ldarray:
        """
        Interpolate pairwise, flattened dimensions. Two (and only two) interpolation dimensions are supported.
        The pairwise coordinates must be present in the attributes. 

        Parameters
        ----------
        **coords
            coordinate values to interpolate at. If dimension is "uv", interpolated coords must be
            "u" and "v".

        flat: bool, default: False
            if False (default), the data is returned as a meshgrid of the two interpolation coordinates.
            If True, the data is returned as pairwise points of the interpolation coordinate. 

        Examples
        --------
        """

        interp_keys = list(coords.keys())
        interp_v1, interp_v2 = [np.atleast_1d(v) for v in coords.values()]

        if len(interp_keys) != 2:
            raise ValueError("Requires a pair of interpolation coordinates.")

        # ensure shape of coords matches if flat
        if (len(interp_v1.shape) > 1) and (interp_v1.shape != interp_v2.shape):
            raise ValueError("Interpolation coordinates must have equal shapes.")

        # coords must be labeled if more than 1D 
        if len(interp_v1.shape) > 1 and not isinstance(interp_v1, ldarray):
            raise ValueError("Interpolation coordinates must be labeled numpy arrays if greater than 1D.")

        if flat:
            if not len(interp_v1) == len(interp_v1):
                raise ValueError("All pair-wise interpolation coords must be equal length.")
            
        # get data coordinates for both interpolated dimensions
        if all([k in self.coords.keys() for k in interp_keys]):
            data = self.transpose((*interp_keys, ...))
            data_coords_m = np.meshgrid(*[self.coords[k] for k in interp_keys], indexing="ij")
            # flatten and stack mesh so coords are Nx2
            data_coords = np.stack(data_coords_m, axis=-1).reshape((-1, 2))
            # flatten interpolated coords in data
            data = np.reshape(data, (len(data_coords), *data.shape[2:]))

        # if data coordinates are flattened into one dimensions, use the attributes to create Nx2 positions
        elif "".join(interp_keys) in self.coords.keys():
            data = self.transpose(("".join(interp_keys), ...))
            data_coords = np.stack([self.attrs[k] for k in interp_keys], axis=-1)

        else:
            raise ValueError(f"Unable to interpolate coordinates {list(self.coords.keys())}")

        # create interpolator, this does handle complex data but performs better if interpolation is done
        # on magnitude and angle separately.
        # set any nan values to 0
        data = np.nan_to_num(data)
        # leave extrapolated values at nan
        abs_data = np.abs(data)
        interp_func_mag = interpolate.CloughTocher2DInterpolator(data_coords, abs_data, fill_value=np.nan)
        interp_func_phasor = interpolate.CloughTocher2DInterpolator(data_coords, data / abs_data, fill_value=np.nan)

        # stack coordinates so shape is ..., 2
        if len(interp_v1.shape) > 1 or flat:
            interp_pos = np.stack((interp_v1, interp_v2), axis=-1).reshape((-1, 2))
        else:
            interp_pos_m = np.meshgrid(interp_v1, interp_v2, indexing="ij")
            interp_pos = np.stack(interp_pos_m, axis=-1).reshape((-1, 2))

        # create result coords
        if flat:
            interp_coords = {"".join(coords.keys()): np.arange(0, len(interp_v1))}
        # interpolated coords are the same as the argument coords if a meshgrid was passed in
        elif len(interp_v1.shape) > 1:
            interp_coords = interp_v1.coords
        # otherwise use the argument values as coords
        else:
            interp_coords = coords

        # evaluate interpolation
        with np.errstate(all="ignore"):
            phasor = interp_func_phasor(interp_pos)
            data_interp = interp_func_mag(interp_pos) * (phasor / np.abs(phasor))

        interp_data = ldarray(
            data_interp.reshape(*[len(np.atleast_1d(v)) for v in interp_coords.values()], *data.shape[1:]),
            coords = dict(
                **interp_coords, **{k: v for k, v in self.coords.items() if k not in (*interp_keys, "".join(interp_keys))}
            )
        )

        # add flattened coordinates as attributes
        if flat:
            interp_data.attrs = {k: v for k, v in coords.items()}

        return interp_data
    
    @classmethod
    def load(cls, filepath: str, **kwargs) -> ldarray:
        """
        Load a ldarray from disk. (.npy)

        Parameters
        ----------
        filepath : str | Path
            filepath of .npy file
        
        **kwargs
            kwargs passed to np.load(). allow_pickle must be set to True if array contains object types,
            or if datetime objects are used as coordinates.
        """
        # load structured array, allow pickled objects to support numpy arrays with object types
        structure = np.load(filepath, **kwargs)

        if structure.dtype.names is not None and "coords" not in structure.dtype.names:
            return np.array(structure)
        
        # pull the dimension labels from the array
        coords_s = structure['coords'][0]
        data = structure['data'][0]

        # build coords from dim structure
        coords = Coords(**{k : coords_s[k][0] for k in coords_s.dtype.names})

        # build attributes
        if "attrs" in structure.dtype.names:
            attrs_s = structure["attrs"][0]
            # cast unitary arrays as single values
            attrs = {
                k: attrs_s[k].item() if attrs_s[k][0].shape == (1,) else attrs_s[k][0] for k in attrs_s.dtype.names
            }
        else:
            attrs = dict()
        
        # return data array
        return ldarray(data, coords=coords, attrs=attrs)
    
    def transpose(self, axes: tuple = None) -> ldarray:
        """
        Transpose axis by dimension name.
        """

        # pass to numpy method if coords are missing
        if self.coords is None: 
            return super().transpose(axes)

        if axes is None:
            return self.T

        # convert axes indices to dimension names
        dims = list(self.coords.keys())
        order = [dims[a] if not isinstance(a, (str, type(Ellipsis))) else a for a in axes]

        order = list(order)
        
        # list of dims skipped with ellipsis
        skipped_dims = [d for d in dims if d not in order]

        if Ellipsis in order:
            # index of ellipsis
            idx = order.index(Ellipsis)
            # add missing dimensions to the order in place of the ellipsis
            for i, d in enumerate(skipped_dims):
                order.insert(idx + i, d)

            # remove ellipsis
            order = [d for d in order if d != Ellipsis]

        # convert dimension name list to axis
        order_idx = [dims.index(d) for d in order]

        # reorder coords
        coords = Coords(
            **{d: dcopy(self.coords[d]) for d in order}, 
            idx_precision=self.coords.idx_precision,
            idx_handlers=self.coords.idx_handlers
        )

        return ldarray(super().transpose(order_idx), coords=coords)


    def reshape_axis(self, **coords) -> ldarray:
        """
        Reshape an axis into multiple dimensions. Keys are existing dimension names to be reshaped,
        values are dictionaries holding the new coordinates for that dimension.

        Examples
        --------
        >>> from np_struct import ldarray
        >>> import numpy as np

        >>> ld = ldarray(np.arange(4), coords=dict(a=(0, 1, 2, 3)))
        >>> ld.reshape_axis(a=dict(b=[1, 2], c=[1, 2]))
        ldarray([[0, 1],
                [2, 3]])
        Coordinates: (2, 2)
        b: [1 2]
        c: [1 2]
        """

        new_shape = []
        new_coords = dict()

        for i, k in enumerate(self.coords.keys()):
            # retain current shape and coordinates for axis not in the kwargs
            if k not in coords.keys():
                new_shape += [self.shape[i]]
                new_coords[k] = self.coords[k]
            # update axis with new shape and coordinates
            else:
                # new shape of this dimension
                new_shape += list([len(np.atleast_1d(vv)) for vv in coords[k].values()])
                new_coords.update(coords[k])

        return ldarray(np.reshape(self, new_shape), coords=new_coords, attrs=self.attrs)



    def plot(
        self,
        xaxis: str = None,
        xfmt: str = "real",
        yfmt: str = "real",
        legend: bool = True,
        ax  = None,
        lines = None,
        ymin: float = None,
        ymax: float = None,
        format_axes: bool = True,
        **kwargs
    ):
        """
        Create line plot for labeled numpy array. 

        Parameters
        ----------
        xaxis : str, optional
            dimension to plot along the x-axis, chooses the first dimension if not provided.

        ax : plt.Axes, optional
            matplotlib axes object

        xfmt : (np.ndarray) -> np.ndarray, optional
            String value that determines how to format the x-axis data before plotting. 
            An arbitrary function is also supported that accepts a 1D numpy array and returns a formatted array.

            The following string values are supported for the xmft or yfmt arguments:
            - "db20" : `20 * np.log10(...)`
            - "db10" : `10 * np.log10(...)`
            - "abs"  : `np.abs(...)`
            - "mag"  : `np.abs(...)`
            - "deg"  : `np.angle(..., deg=True)`
            - "rad"  : `np.angle(..., deg=False)`
            - "angle": `np.angle(..., deg=False)`
            - "real" : `np.real(...)`
            - "imag" : `np.imag(...)`
            - "deg2rad" : `np.deg2rad(...)`
            - "rad2deg" : `np.rad2deg(...)`

        yfmt : (np.ndarray) -> np.ndarray, optional
            String value that determines how to format the y-axis data before plotting. 
            An arbitrary function is also supported that accepts a 1D numpy array and returns a formatted array.

        **kwargs
            keys that are in coordinates are passed to .sel(). Remaining kwargs are passed to ax.plot()

        """

        # create axes if one is not provided
        if ax is None:
            import matplotlib.pyplot as plt
            ax = plt.gca()

        # plot along first dimension by default
        if xaxis is None:
            xaxis = list(self.coords.keys())[0]

        # select a format function from one of the defaults if provided as a string
        ylabel = ""
        yfmt_str = yfmt
        if isinstance(yfmt, str):
            ylabel = yfmt
            yfmt = utils.DATA_FMT_FUNC[yfmt]

        if isinstance(xfmt, str):
            xfmt = utils.DATA_FMT_FUNC[xfmt]

        # xaxis coords
        xaxis_coords = xfmt(self.coords[xaxis])

        # select data
        sel_coords = {k: np.atleast_1d(kwargs.pop(k)) for k in self.coords.keys() if k in kwargs.keys()}
        data = self.sel(**sel_coords)

        # coords with more than one value (other than the x-axis)
        other_coords = {k: v for k, v in data.coords.items() if k != xaxis and len(v) > 1}
        # coords with only one value, these will not be included in legend since they're the same for all lines
        unitary_coords = {k: v for k, v in data.coords.items() if k != xaxis and len(v) == 1}
        # label for title with all unitary coords
        unitary_label = ", ".join([utils.format_label(k, v.item()) for k, v in unitary_coords.items()])

        # all combinations of coordinates
        combinations = list(product(*other_coords.values()))

        lines_new = []

        for i, comb_i in enumerate(combinations):
            # get single combination, only dimension should be x-axis
            coords_dict = {k: comb_i[i] for (i, k) in enumerate(other_coords.keys())}
            ln_data = data.sel(**coords_dict).squeeze()

            # update line data if lines were provided
            if lines is not None:
                lines[i].set_ydata(yfmt(ln_data))
            # add lines to plot
            else:
                # build legend label
                label = ", ".join([utils.format_label(k, v) for k, v in coords_dict.items()])
                lines_new += ax.plot(xaxis_coords, yfmt(ln_data), label=label, **kwargs)

        if lines is None and format_axes:

            if legend and len(combinations) > 1 and len(combinations) < 7:
                ax.legend()

            ax.set_xlabel(xaxis)
            ax.set_title(f"{unitary_label}", fontsize="medium")
            ax.grid(True)

            # set upper/lower limit to a multiple of 5 for dB plot.
            if yfmt_str in ("db20", "db10"):
                if ymax is None:
                    ymax = np.ceil(np.nanmax(yfmt(data)) / 5) * 5
                if ymin is None:
                    ymin = np.floor(np.nanmin(yfmt(data)) / 5) * 5
                    # clip to - 40dB range
                    ymin = np.clip(ymin, ymax - 40, None)

            ymin = ax.get_ylim()[0] if ymin is None else ymin
            ymax = ax.get_ylim()[1] if ymax is None else ymax

            try:
                ax.set_ylim((ymin, ymax))
            except:
                pass
            
            # if polar axes, add the ylabel to the last tick marker
            if ax.name == "polar":
                ax.set_theta_zero_location('N') 
                ax.set_theta_direction(-1) 

                # polar always interprets the data in radians, set the plot range to be from -180° to 180°.
                ax.set_thetalim(-np.pi, np.pi)
                ax.set_thetagrids(range(-180, 180, 45))
                ax.tick_params(labelsize='small')

                # add label to last tick marker
                labels = [f"{t:.0f}" for t in ax.get_yticks()]
                labels[-1] += ("dB" if yfmt_str in ("db20", "db10") else ylabel[:3])
                ax.set_yticks(ax.get_yticks(), labels) 

            # setup cartesian axes limits
            else:
                ax.set_ylabel(ylabel)
                ax.set_xlim([np.nanmin(xaxis_coords), np.nanmax(xaxis_coords)])

            return lines_new
        else:
            return lines

    def pcolormesh(
        self,
        xaxis: str,
        yaxis: str,
        xfmt: str = "real",
        yfmt: str = "real",
        zfmt: str = "real",
        ax  = None,
        mesh = None,
        colorbar : dict = True,
        **kwargs
    ):
        """
        Create pcolormesh plot for labeled numpy array. 

        Parameters
        ----------
        xaxis : str, optional
            dimension to plot along the x-axis

        yaxis : str, optional
            dimension to plot along the y-axis

        xfmt : (np.ndarray) -> np.ndarray, optional
            String value that determines how to format the x-axis data before plotting. 
            An arbitrary function is also supported that accepts a 1D numpy array and returns a formatted array.

            The following string values are supported for the xfmt or yfmt arguments:
            - "db20" : `20 * np.log10(...)`
            - "db10" : `10 * np.log10(...)`
            - "abs"  : `np.abs(...)`
            - "deg"  : `np.angle(..., deg=True)`
            - "rad"  : `np.angle(..., deg=False)`
            - "angle": `np.angle(..., deg=False)`
            - "real" : `np.real(...)`
            - "imag" : `np.imag(...)`
            - "deg2rad" : `np.deg2rad(...)`
            - "rad2deg" : `np.rad2deg(...)`

        yfmt : (np.ndarray) -> np.ndarray, optional
            String value that determines how to format the y-axis data before plotting. 
            An arbitrary function is also supported that accepts a 1D numpy array and returns a formatted array.

        zfmt : (np.ndarray) -> np.ndarray, optional
            String value that determines how to format the z-axis data before plotting. 
            An arbitrary function is also supported that accepts a 2D numpy array and returns a formatted array.


        **kwargs
            keys that are in coordinates are passed to .sel(). Remaining kwargs are passed to ax.pcolormesh()

        """

        # create axes if one is not provided
        if ax is None:
            import matplotlib.pyplot as plt
            ax = plt.gca()

        if colorbar is True:
            colorbar = dict()

        # select a format function from one of the defaults if provided as a string
        zlabel = ""
        if isinstance(zfmt, str):
            zlabel = zfmt
            zfmt = utils.DATA_FMT_FUNC[zfmt]

        if isinstance(xfmt, str):
            xfmt = utils.DATA_FMT_FUNC[xfmt]

        if isinstance(yfmt, str):
            yfmt = utils.DATA_FMT_FUNC[yfmt]

        # select data
        sel_coords = {k: np.atleast_1d(kwargs.pop(k)) for k in self.coords.keys() if k in kwargs.keys()}
        data = self.sel(**sel_coords)

        # data must have only 2 dimensions at this point
        if data.squeeze().ndim != 2:
            raise ValueError("Data must have only 2 dimensions.")
        
        # coords with only one value, these will not be included in legend since they're the same for all lines
        unitary_coords = {k: v for k, v in data.coords.items() if k != xaxis and len(v) == 1}
        # label for title with all unitary coords
        unitary_label = ", ".join([utils.format_label(k, v.item()) for k, v in unitary_coords.items()])

        data = data.squeeze().transpose((yaxis, xaxis))

        # add new colormesh object to plot
        if mesh is None:
            mesh = ax.pcolormesh(xfmt(data.coords[xaxis]), yfmt(data.coords[yaxis]), zfmt(data), **kwargs)

            if isinstance(colorbar, dict):
                c_kwargs = dict(label=zlabel, **colorbar) if "label" not in colorbar.keys() else colorbar
                ax.figure.colorbar(mesh, **c_kwargs)

        # update existing colormesh
        else:
            mesh.set_array(zfmt(data))
        
        ax.set_xlabel(xaxis)
        ax.set_title(f"{unitary_label}", fontsize="medium")
        ax.set_ylabel(yaxis)

        return mesh