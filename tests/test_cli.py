from mechchar import __version__
from mechchar.cli import main


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_the_test_print_is_written_without_gtk(tmp_path, capsys):
    import pytest

    pytest.importorskip("ortools")
    pytest.importorskip("trimesh")
    assert main(["--prueba-impresion", str(tmp_path), "--pasador", "3"]) == 0
    out = capsys.readouterr().out
    assert "holgura 0.1 mm" in out and "placa" in out
    assert (tmp_path / "piezas" / "tira_holguras.stl").exists()
    assert (tmp_path / "manifiesto.json").exists() and (tmp_path / "placas").is_dir()


def test_the_test_print_rejects_a_bad_pin_diameter(tmp_path, capsys):
    import pytest

    pytest.importorskip("ortools")
    pytest.importorskip("trimesh")
    assert main(["--prueba-impresion", str(tmp_path), "--pasador", "-1"]) == 2
    assert "No se pudo armar la prueba" in capsys.readouterr().err
