"""Carga de los datos publicados en la app (laboratorio/datos.py) con descargas simuladas, sin red."""
import io
import os
import time
import urllib.error

import pytest

from laboratorio import datos as d


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "CACHE", tmp_path)
    monkeypatch.setenv("USAR_LOCAL", "0")
    return tmp_path


def descarga(contenido=None, error=None, llamadas=None):
    def urlopen(req, timeout):
        if llamadas is not None:
            llamadas.append(req.full_url)
        if error:
            raise error
        return io.BytesIO(contenido)
    return urlopen


def envejecer(ruta):
    viejo = time.time() - d.VIGENCIA - 60
    os.utime(ruta, (viejo, viejo))


def test_descarga_si_no_hay_copia(cache, monkeypatch):
    llamadas = []
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(b"nuevo", llamadas=llamadas))
    assert d._ruta("resumen.json").read_bytes() == b"nuevo"
    assert llamadas == [d.ORIGEN + "resumen.json"] and not list(cache.glob("*.tmp"))


def test_no_descarga_si_la_copia_esta_vigente(cache, monkeypatch):
    (cache / "resumen.json").write_bytes(b"vigente")
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(error=AssertionError("no debía descargar")))
    assert d._ruta("resumen.json").read_bytes() == b"vigente"


def test_reemplaza_la_copia_vencida(cache, monkeypatch):
    (cache / "resumen.json").write_bytes(b"viejo")
    envejecer(cache / "resumen.json")
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(b"nuevo"))
    assert d._ruta("resumen.json").read_bytes() == b"nuevo"


@pytest.mark.parametrize("error", [urllib.error.URLError("sin red"), TimeoutError("lento"),
                                   urllib.error.HTTPError("u", 503, "no", {}, None)])
def test_si_falla_la_descarga_sigue_con_la_copia_vencida(cache, monkeypatch, capsys, error):
    (cache / "resumen.json").write_bytes(b"viejo")
    envejecer(cache / "resumen.json")
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(error=error))
    assert d._ruta("resumen.json").read_bytes() == b"viejo"
    assert "copia anterior" in capsys.readouterr().err


def test_una_descarga_vacia_no_reemplaza_la_copia(cache, monkeypatch):
    (cache / "resumen.json").write_bytes(b"viejo")
    envejecer(cache / "resumen.json")
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(b""))
    assert d._ruta("resumen.json").read_bytes() == b"viejo"


def test_sin_copia_el_error_sube(cache, monkeypatch):
    monkeypatch.setattr(d.urllib.request, "urlopen", descarga(error=urllib.error.URLError("sin red")))
    with pytest.raises(urllib.error.URLError):
        d._ruta("resumen.json")


def test_datos_conserva_la_carga_anterior_si_la_recarga_falla(monkeypatch):
    anterior = d.Datos(None, None, None, {"a": 1}, {}, {}, leido=time.time() - d.VIGENCIA - 60)
    monkeypatch.setattr(d, "_DATOS", anterior)
    monkeypatch.setattr(d, "cargar", lambda: (_ for _ in ()).throw(ValueError("parquet ilegible")))
    assert d.datos() is anterior


def test_datos_sin_carga_anterior_deja_subir_el_error(monkeypatch):
    monkeypatch.setattr(d, "_DATOS", None)
    monkeypatch.setattr(d, "cargar", lambda: (_ for _ in ()).throw(ValueError("parquet ilegible")))
    with pytest.raises(ValueError):
        d.datos()
