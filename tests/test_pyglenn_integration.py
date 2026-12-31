"""Exercise the actual bundled PyGlenn catalog without a fallback calculator."""

import numpy as np
import pytest

from difflow.pyglenn_import import import_species_data
from difflow.thermo import IdealThermo

pg = pytest.importorskip("pyglenn")


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("strict", [False, True])
def test_real_glenn_gases(strict):
    names = "O2 CO2 H2O CH4 CO H2 N2".split()
    data = import_species_data(names, strict=strict)
    print(f"pyglenn {pg.__version__}, bundled catalog, imported {sorted(data)}")
    assert set(data) == set(names)
    thermo = IdealThermo(data)
    with pg.ThermochemicalCalculator() as calc:
        print(f"R = {calc.r_ref}")
        for name in names:
            # Exact database searches still match both CO and Co.
            matches = calc.get_available_species(name, exact_match=True, phase_detail="gas")
            record, = [r for r in matches if r.name == name]
            assert data[name].MW == pytest.approx(record.molecular_weight)
            assert data[name].Hf == pytest.approx(record.heat_of_formation_298K)
            assert np.isfinite(data[name].Cp_coeffs).all()
            reference = calc.calculate_properties(record.id, 650.0).cp
            # Point regression only, not an error bound over the entire fit window.
            assert float(thermo.Cp_ig(name, 650.0)) == pytest.approx(reference, rel=0.003)


def test_real_glenn_partial_window():
    # CH4 starts at 200 K. Four valid samples remain in the first window.
    data = import_species_data("CH4", T_fit_range=(100, 500), n_fit_points=5, strict=True)
    assert "CH4" in data
    with pytest.raises(ValueError, match=r"pyglenn .*CH4.*Only 3 valid"):
        import_species_data("CH4", T_fit_range=(100, 400), n_fit_points=4, strict=True)
