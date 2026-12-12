import unittest
from np_struct import ldarray, Coords, utils
import numpy as np
from numpy import testing as npt
import datetime as dt
from dateutil import relativedelta as rdt    
import os

from scipy import ndimage
import numpy as np


class TestLdArray(unittest.TestCase):

    def test_exact_index(self):
        coords = dict(a=np.arange(0, 20), b=['data1', 'data2', 'data3'])
        data = np.arange(60).reshape(20, 3)
        ld = ldarray(data, coords=coords)

        npt.assert_array_equal(ld.sel(a=slice(3, 6), b='data2'), np.array([10, 13, 16, 19]))
        npt.assert_array_equal(ld.sel(a=slice(3, 6), b='data1').coords["a"], [3, 4, 5, 6])

        npt.assert_array_equal(ld.sel(a=19, b=slice('data2', 'data3')), np.array([58, 59]))

        npt.assert_array_equal(ld[1], np.array([3,4,5]))

        ld[dict(a=15, b='data3')] = 3
        npt.assert_array_equal(ld[1], np.array([3,4,5]))
        npt.assert_array_equal(ld[15, 2], 3)

    def test_advanced_indexing(self):
        coords = dict(a=np.arange(0, 20), b=['data1', 'data2', 'data3'])
        data = np.arange(60).reshape(20, 3)
        ld = ldarray(data, coords=coords)

        ld_1 = ld[:, np.array([1, 0])]
        npt.assert_array_equal(ld_1, data[:, np.array([1, 0])])
        npt.assert_array_equal(ld_1.coords["b"], ["data2", "data1"])
        npt.assert_array_equal(ld_1.coords["a"], np.arange(0, 20))

        ld_2 = ld[np.array([1, 0]), 0]
        npt.assert_array_equal(ld_2, data[np.array([1, 0]), 0])
        npt.assert_array_equal(ld_2.coords["a"], [1, 0])


    def test_float_index(self):

        coords = dict(a=['data1', 'data2'], b=np.arange(0, 20, 0.2))
        data = np.arange(200).reshape(2, 100)
        ld = ldarray(data, coords=coords)

        npt.assert_array_equal(ld.sel(b=19.6), np.array([98, 198]))
        npt.assert_array_equal(ld.sel(b=slice(15, 16), a="data1"), [75, 76, 77, 78, 79, 80])
        npt.assert_array_almost_equal(ld.sel(b=slice(15, 16), a="data1").coords["b"], np.arange(15, 16.2, 0.2))

        ld[dict(b = 0.2)] = 77
        ld.sel(b = 0.2)

        npt.assert_array_equal(ld.sel(b = 0.2), np.array([77, 77]))
        npt.assert_array_equal(ld.sel(b = 0.2).coords["a"], ['data1', 'data2'])
        npt.assert_array_equal(list(ld.sel(b = 0.2).coords.keys()), ["a"])

        npt.assert_array_equal(ld.sel(b=19.6), np.array([98, 198]))

        self.assertTrue(isinstance(np.sum(ld, axis=0), np.ndarray))
        self.assertTrue(np.sum(ld, axis=0).shape == (100,))

    def test_dates(self):

        start = dt.date(2014, 12, 13)
        date = [start + rdt.relativedelta(days = i) for i in range(12)]
        ld = ldarray(np.arange(12), coords=dict(date=date))

        npt.assert_array_equal(ld.sel(date = dt.date(2014, 12, 14)), 1)
        npt.assert_array_equal(ld.sel(date = "2014-12-23T00:00"), 10)

        ld[dict(date = dt.date(2014, 12, 14))] = 10

        ld_slc = ld.sel(date = slice(dt.date(2014, 12, 14), dt.date(2014, 12, 16)))
        npt.assert_array_equal(ld_slc, [10, 2, 3])
        npt.assert_array_equal([d.day for d in ld_slc.coords["date"]], [d.day for d in date[1:4]])

    def test_drop_coords_math(self):

        ld = ldarray(np.ones((12, 12)), coords=dict(a=np.arange(12), b=np.ones(12)))

        self.assertTrue(ld.flatten().coords is None)
        self.assertTrue(ld.reshape(-1, 2).coords is None)

    def test_index_precision(self):

        coords = Coords(a=[1.2, 2.4, 3.1], b=[4,5], idx_precision=dict(a=1e-2))
        ld = ldarray([[10, 11],[12, 13],[14, 15]], coords=coords, dtype=np.float64)

        with self.assertRaises(IndexError):
            ld[dict(a=1.21)]

        npt.assert_array_equal(ld[dict(a=1.201)], [10, 11])

    def test_interpolation_real(self):
        
        # avoid interpolating at the endpoints, it's close to the right value but hard to test exactly
        t = np.linspace(0, 2 * np.pi, 21)
        t_int = np.linspace(0.5, 5.5, 61)

        data = np.array([np.sin(t), np.cos(t)])

        ld = ldarray(data, coords = dict(a=["sin", "cos"], t=t))

        ld_int = ld.interpolate(t=t_int)

        # interpolate each separately to make sure the result doesn't change
        ld_int_sin = ld.interpolate(t=t_int, a="sin")
        ld_int_cos = ld.interpolate(t=t_int, a="cos")

        # import matplotlib.pyplot as plt
        # plt.plot(t_int, ld_int.T)
        # plt.plot(t, ld.T, marker=".", linestyle="")

        # plt.plot(t_int, ld_int_sin.T)
        # plt.plot(t, ld[0].T, marker=".", linestyle="")
        # plt.plot(t_int, ld_int_cos.T)
        # plt.plot(t, ld[1].T, marker=".", linestyle="")

        np.testing.assert_array_almost_equal(ld_int.sel(a="sin"), np.sin(t_int), decimal=2)
        np.testing.assert_array_almost_equal(ld_int.sel(a="cos"), np.cos(t_int), decimal=2)
        np.testing.assert_array_almost_equal(ld_int_sin.squeeze(), np.sin(t_int), decimal=2)
        np.testing.assert_array_almost_equal(ld_int_cos.squeeze(), np.cos(t_int), decimal=2)

    def test_interpolation_complex(self):
        
        # avoid interpolating at the endpoints, it's close to the right value but hard to test exactly
        t = np.linspace(0, 2 * np.pi, 21)
        t_int = np.linspace(0.5, 5.5, 61)

        data = np.array([np.exp(1j * t), np.exp(0.5 * 1j * t)])

        ld = ldarray(data, coords = dict(a=["exp(t)", "exp(0.5t)"], t=t))

        ld_int = ld.interpolate(t=t_int)

        # import matplotlib.pyplot as plt
        # plt.plot(ld_int[0].real, ld_int[0].imag)
        # plt.plot(ld[0].real, ld[0].imag, marker=".", linestyle="")
        # plt.gca().set_aspect("equal")

        # plt.plot(ld_int[1].real, ld_int[1].imag)
        # plt.plot(ld[1].real, ld[1].imag, marker=".", linestyle="")

        np.testing.assert_array_almost_equal(ld_int.sel(a="exp(t)"), np.exp(1j * t_int), decimal=2)
        np.testing.assert_array_almost_equal(ld_int.sel(a="exp(0.5t)"), np.exp(0.5 * 1j * t_int), decimal=2)

    def test_ldarray_indexing(self):
        coords = dict(a=[1, 2], b=['data1', 'data2', 'data3'])
        ld = ldarray([[10, 8, 6], [0, 2, 4]], coords=coords)

        a_int = ldarray(np.ones((2, 2)), coords=dict(x=[0, 1], y=[0, 1]))
        data = ld.interpolate(a = a_int)

        # interpolated shape is (3, 2, 2), 3 is the "b" column that is moved to the front, ahead
        # of the 2x2 meshgrid. Each 2x2 array is the different values of b at a=1.
        ref = np.array([
            [[10, 10], [10, 10]],
            [[ 8,  8], [ 8,  8]],
            [[ 6,  6], [ 6,  6]]]
        )
        np.testing.assert_array_equal(data, ref)

        # check coordinates
        np.testing.assert_array_equal(data.coords["b"], coords["b"])
        np.testing.assert_array_equal(data.coords["x"], [0, 1])
        np.testing.assert_array_equal(data.coords["y"], [0, 1])

    def test_ldarray_indexing2(self):
        # test index values that are ldarrays

        coords = dict(a=np.arange(3), b=np.arange(10, 16), c=np.arange(3))
        data = np.arange(54).reshape(3, 6, 3)
        ld = ldarray(data, coords=coords)

        # index must include all coordinates and have the same shape as the data,
        # except the indexing dimension (in this case "b")
        idx_v = np.ones((3, 2, 2, 3)) * 10
        idx_v[0, 0, :] = 12
        idx_v[2, 1, :] = 11

        idx = ldarray(idx_v, coords=dict(a=np.arange(3), new1=[12, 11], new2=[6, 7], c=np.arange(3)))
        result = ld.sel(b=idx)

        # both values of new2 axis should be at b=12 for the a=0, new1=12 dimension
        np.testing.assert_array_almost_equal(result.sel(a=0, new1=12)[0], ld.sel(a=0, b=12))
        np.testing.assert_array_almost_equal(result.sel(a=0, new1=12)[1], ld.sel(a=0, b=12))
        np.testing.assert_array_almost_equal(result.sel(a=0, new1=11)[0], ld.sel(a=0, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=0, new1=11)[1], ld.sel(a=0, b=10))

        # both new1 and new2 should be at b=10 for the a=1 dimension
        np.testing.assert_array_almost_equal(result.sel(a=1)[0, 0], ld.sel(a=1, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=1)[1, 0], ld.sel(a=1, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=1)[0, 1], ld.sel(a=1, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=1)[1, 1], ld.sel(a=1, b=10))

        # both values of new 2 should be at b=11 for the a=2, new1=11 dimension
        np.testing.assert_array_almost_equal(result.sel(a=2, new1=12)[0], ld.sel(a=2, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=2, new1=12)[1], ld.sel(a=2, b=10))
        np.testing.assert_array_almost_equal(result.sel(a=2, new1=11)[0], ld.sel(a=2, b=11))
        np.testing.assert_array_almost_equal(result.sel(a=2, new1=11)[1], ld.sel(a=2, b=11))

        self.assertTrue(utils.check_coords(result.coords, idx.coords), "coords are not equal.")

    def test_interpolation_nan(self):
        t = np.linspace(0, 2 * np.pi, 21)
        t_int = np.linspace(1, 2, 61)

        data = np.array([np.exp(1j * t), np.exp(0.5 * 1j * t)])

        ld = ldarray(data, coords = dict(a=["exp(t)", "exp(0.5t)"], t=t))

        # set end points to nan
        ld[:, -5:] = np.nan

        data = ld.interpolate(t=t_int).sel(a="exp(t)")
        np.testing.assert_array_almost_equal(data, np.exp(1j * t_int), decimal=2)

    def test_interpolation_round_single(self):

        t = np.linspace(0, 2 * np.pi, 21)
        t_int = np.linspace(0.5, 5.5, 61)

        data = np.array([np.sin(t)])
        ld = ldarray(data, coords = dict(a=0, t=t))

        np.testing.assert_array_almost_equal(ld.interpolate(a=[-1e-7], t=t_int)[0], np.sin(t_int), decimal=2)

    def test_interpolation_flat(self):
        # avoid interpolating at the endpoints, it's close to the right value but hard to test exactly
        t = np.linspace(0, 2 * np.pi, 21)

        data = np.array([np.sin(t), np.cos(t)])
        ld = ldarray(data, coords = dict(a=["sin", "cos"], t=t))

        coords = dict(t = [0, 3, 6], a=["sin", "sin", "cos"])
        ld.interpolate(**coords, flat=True)

    def test_interpolate_2d(self):
        # test 2d interpolator on flattened data
        u = np.linspace(-1, 1, 21)
        v = np.linspace(-1, 1, 21)

        u_m, v_m = np.meshgrid(u, v)
        z = np.cos(u_m) * np.cos(v_m)

        data = ldarray(z, coords=dict(u=u, v=v))

        u_int = np.linspace(-1, 1, 141)
        v_int = np.linspace(-1, 1, 141)

        # interpolate_from_flat should work on meshgrid data as well. It is slower and not as accurate, but
        # should be reasonably close
        d1 = data.interpolate(u=u_int, v=v_int)
        d2 = data.interpolate_from_flat(u=u_int, v=v_int)
        np.testing.assert_array_less(np.mean(np.abs(d1 - d2)), 0.002)

        # interpolate with pairwise points
        data_flat = data.interpolate(u=u_m.flatten(), v=v_m.flatten(), flat=True)

        np.testing.assert_array_almost_equal(np.reshape(data_flat, (21, 21)), data)
        # flattened coords should be labeled 0-N, where N is the number of pairwise points
        np.testing.assert_array_almost_equal(data_flat.uv, np.arange(21*21))

        # interpolate the flattened data to get back to the original data
        data_round_trip = data_flat.interpolate_from_flat(u=u, v=v)
        np.testing.assert_array_almost_equal(data_round_trip, data)

    def test_interpolaton_with_coords(self):

        t = np.linspace(0, 2 * np.pi, 21)

        data = np.array([np.sin(t), np.cos(t)])
        ld = ldarray(data, coords = dict(a=["sin", "cos"], t=t))

        int_values = ldarray([0, np.pi/2, np.pi], coords=dict(a_int=("a", "b", "c")))
        ld_int = ld.interpolate(t=int_values)

        # check that interpolation with coordinates does not change the data
        np.testing.assert_array_almost_equal(ld_int, ld.interpolate(t=[0, np.pi/2, np.pi]))
        # check interpolated coordinates
        self.assertEqual(list(ld_int.coords.keys()), ["a", "a_int"])
        self.assertEqual(tuple(ld_int.coords["a_int"]), ("a", "b", "c"))

    def test_save(self):
        
        coords = dict(a=['data1', 'data2'], b=np.arange(0, 20, 0.2))
        data = np.arange(200).reshape(2, 100)
        attrs = dict(attr1="test1", attr2="...test2")
        ld = ldarray(data, coords=coords, attrs=attrs)

        ld.save("ld_temp_file.npy")
        ld_load = ldarray.load("ld_temp_file.npy")

        np.testing.assert_array_equal(ld_load, ld)

        # check attributes were loaded correctly
        self.assertEqual(ld_load.attrs, attrs)
        os.remove("ld_temp_file.npy")

    def test_get_coordinate(self):

        b = np.arange(0, 20, 0.2)
        coords = dict(size=['data1', 'data2'], b=b)
        data = np.arange(200).reshape(2, 100)
        ld = ldarray(data, coords=coords)

        np.testing.assert_array_equal(ld.b, b)
        # check that existing attributes are not affected if there is a name collision
        self.assertEqual(ld.size, 200)

    def test_str(self):

        coords = dict(b=['col1', 'col2', 'col3'])
        ld = ldarray([10, 11, 12], coords=coords, attrs=dict(metadata1="test"), dtype=np.float64)
        ld.attrs["metadata2"] = [1, 2]

        ref = (
            "ldarray([10., 11., 12.])\nCoordinates: (3,)\n  b: ['col1' 'col2' 'col3']\nAttributes: \n  "
            "metadata1: test\n  metadata2: [1, 2]\n"
        )

        self.assertEqual(str(ld), ref)

    def test_rename(self):

        coords = Coords(a=[1.2, 2.4, 3.1], b=[4,5], idx_precision=dict(a=1e-2))
        ld = ldarray([[10, 11],[12, 13],[14, 15]], coords=coords, dtype=np.float64)

        new_ld = ld.rename(a="j")

        np.testing.assert_array_equal(new_ld.sel(j=2.4), [12, 13])

        # check that indexing tolerance was maintained
        with self.assertRaises(IndexError):
            new_ld[dict(j=1.21)]

        npt.assert_array_equal(new_ld[dict(j=1.201)], [10, 11])

    def test_attribute_selection(self):

        coords = dict(a=['data1', 'data2'], b=np.arange(0, 20, 0.2))
        data = np.arange(200).reshape(2, 100)
        attrs = dict(attr1="test1", attr2="...test2", attr3=np.array([9, 8]))
        ld = ldarray(data, coords=coords, attrs=attrs)

        # check that attributes are passed to the indexed copy of the array
        ld_sel = ld.sel(a="data1")

        # change the attribute on the original array and verify the copy isn't affected
        ld.attrs["attr3"] = np.array([[8, 7]])

        self.assertEqual(ld_sel.attr1, attrs["attr1"])
        self.assertEqual(ld_sel.attr2, attrs["attr2"])
        np.testing.assert_array_equal(ld_sel.attr3, attrs["attr3"])

    def test_expand(self):

        t = np.linspace(0, 2 * np.pi, 21)

        data = np.array([np.sin(t), np.cos(t)])
        ld = ldarray(data, coords = dict(a=["sin", "cos"], t=t))

        ld_expand = ld.expand(b = [0, 3], m = 0)

        np.testing.assert_array_almost_equal(ld_expand.sel(b=0).squeeze(), ld)
        np.testing.assert_array_almost_equal(ld_expand.sel(b=3).squeeze(), ld)

        self.assertEqual(list(ld_expand.coords.keys()), ['a', 't', 'b', 'm'])

if __name__ == '__main__':
    unittest.main()