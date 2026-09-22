"""Navigation checks for the additive derivative gallery, without a network relay."""
import importlib.util
import json
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('derivative_gallery',HERE/'gallery_extension.py')
gallery=importlib.util.module_from_spec(spec)
spec.loader.exec_module(gallery)


def test_idempotent_extension_preserves_base_bytes():
    source='<html>\r\n<section id="non-cartan">old</section><h2>Complete gallery</h2>old gallery\r\n</html>'
    first=gallery.inject(source,'<section>derivatives</section>',288,29)
    second=gallery.inject(first,'<section>derivatives</section>',288,29)
    assert first==second
    assert gallery.base_gallery(first).encode()==source.encode()
    assert first.count(gallery.START)==first.count(gallery.NAV_START)==1


def test_rejects_broken_markers():
    with pytest.raises(ValueError):gallery.base_gallery(gallery.START+'missing end')
    with pytest.raises(ValueError):gallery.base_gallery(2*(gallery.START+gallery.END))


def test_archive_paths_are_normalized(tmp_path):
    path=tmp_path/'catalogue.json'
    path.write_text(json.dumps({'archives':[{'file':'x.zip','contents':['data/maps/a.npz','derivatives/rendered/figures/a.png']}]}))
    mapping,archives=gallery.archive_mapping([path])
    assert mapping=={'derivatives/data/maps/a.npz':'x.zip','derivatives/rendered/figures/a.png':'x.zip'}
    assert len(archives)==1


def test_current_and_stress_derivatives_remain_distinct():
    for key in ['dT_dT','d2T_d2T']:
        assert gallery.current_content({'keys':[key]})=='stress'
    for key in ['dJH_dJH','d2JH_d2JH']:
        assert gallery.current_content({'keys':[key]})=='cartan'
    for key in ['dJE_dJF','d2JE_d2JF']:
        assert gallery.current_content({'keys':[key]})=='noncartan'
