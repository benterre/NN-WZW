"""Keep bulk arrays, pilot artifacts and browser state outside compact downloads."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('derivative_package',HERE/'package_gallery.py')
package=importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


def test_compact_selection_prunes_private_and_bulk_directories(tmp_path):
    allowed=['index.html','derivatives/README.md','derivatives/data/manifest.json',
             'derivatives/coefficients/N2_k3.npz','derivatives/stress_work/production/recipes.pkl',
             'derivatives/browser_verification/results.json','derivatives/recipes.pkl','derivatives/current_scaling/results.json']
    excluded=['derivatives/data/maps/large.npz','derivatives/rendered/figures/unfeatured.png',
              'derivatives/pilot/coefficients/test.npz','derivatives/stress_work/size_pilot/results.json',
              'derivatives/browser_verification/isolated_browser_profile/credentials.json',
              'derivatives/gallery_previews/a.webp','derivatives/publication_internal.json',
              'derivative_gallery_smoke.html']
    for name in allowed+excluded:
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('{}')
    actual={path.relative_to(tmp_path).as_posix() for path in package.selection(tmp_path)}
    assert set(allowed)==actual


def test_combined_archive_guide_has_correct_scope_and_extraction_root():
    assert '1,085' in package.GUIDE and '797 plus 288' in package.GUIDE
    assert 'AT THE ATLAS ROOT' in package.GUIDE
    assert 'do not extract them inside the derivatives subdirectory' in package.GUIDE
