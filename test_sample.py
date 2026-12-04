import pytest

from .core import *

def test_negative_t_present():
    with pytest.raises(Exception):
        SFHBase(t_present = -1000)

def test_negative_t_present_Quantity():
    with pytest.raises(ValueError):
        SFHBase(t_present = 0*u.Myr)

def test_no_t_present():
    test_Base = SFHBase()
    assert test_Base.t_present == (13583*u.Myr)


#def test_non_converted_time_unit():
  #with pytest.raises(Exception):
        # SFHBase(t_present = int(4e9) * u.s)