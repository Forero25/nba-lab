"""Pruebas sin red de la descarga: Parquets sintéticos en una carpeta temporal."""
import io
import urllib.error

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import descargar


def parquet(clave, filas=2, quitar=()):
    """Bytes de un Parquet con las columnas que espera el pipeline (menos las de `quitar`)."""
    cols = {c: list(range(filas)) for c in descargar.COLUMNAS[clave] if c not in quitar}
    buf = io.BytesIO()
    pq.write_table(pa.table(cols), buf)
    return buf.getvalue()


def servidor(respuestas):
    """Sustituto de bajar(): escribe en destino.tmp lo que diga `respuestas` para esa URL."""
    llamadas = []

    def bajar(url, destino):
        llamadas.append(url)
        destino.with_name(destino.name + ".tmp").write_bytes(respuestas[url])

    bajar.llamadas = llamadas
    return bajar


def test_validar_acepta_parquet_completo(tmp_path):
    for clave in descargar.ARCHIVOS:
        ruta = tmp_path / f"{clave}.parquet"
        ruta.write_bytes(parquet(clave, filas=3))
        assert descargar.validar(clave, ruta) == 3


@pytest.mark.parametrize("contenido, motivo", [
    (b"<html>Not Found</html>", "no es un Parquet"),
    (b"", "no es un Parquet"),
])
def test_validar_rechaza_lo_que_no_es_parquet(tmp_path, contenido, motivo):
    ruta = tmp_path / "pbp.parquet"
    ruta.write_bytes(contenido)
    with pytest.raises(ValueError, match=motivo):
        descargar.validar("pbp", ruta)


def test_validar_rechaza_parquet_truncado(tmp_path):
    ruta = tmp_path / "pbp.parquet"
    ruta.write_bytes(parquet("pbp")[:-100])  # lo que deja un corte a mitad de la descarga
    with pytest.raises(ValueError, match="no es un Parquet"):
        descargar.validar("pbp", ruta)


def test_validar_rechaza_columnas_que_faltan_y_parquet_vacio(tmp_path):
    ruta = tmp_path / "box.parquet"
    ruta.write_bytes(parquet("box", quitar=("did_not_play",)))
    with pytest.raises(ValueError, match="did_not_play"):
        descargar.validar("box", ruta)
    ruta.write_bytes(parquet("box", filas=0))
    with pytest.raises(ValueError, match="no tiene filas"):
        descargar.validar("box", ruta)


def test_un_archivo_malo_no_reemplaza_al_bueno(tmp_path):
    destino = tmp_path / "pbp_2026.parquet"
    bueno = parquet("pbp", filas=5)
    destino.write_bytes(bueno)
    bajar = servidor({"u": parquet("pbp", quitar=("type_text",))})
    with pytest.raises(ValueError, match="type_text"):
        descargar.traer("pbp", "u", destino, bajar)
    assert destino.read_bytes() == bueno and not list(tmp_path.glob("*.tmp"))


def test_main_baja_las_dos_temporadas(tmp_path, monkeypatch):
    monkeypatch.setattr(descargar, "temporadas", lambda: [2026, 2027])
    respuestas = {f"{descargar.FUENTE}/{p.format(t=t)}": parquet(c) for t in (2026, 2027) for c, p in descargar.ARCHIVOS.items()}
    bajar = servidor(respuestas)
    descargar.main(crudo=tmp_path, bajar=bajar)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["box_2026.parquet", "box_2027.parquet", "pbp_2026.parquet", "pbp_2027.parquet"]
    assert len(bajar.llamadas) == 4


class Respuesta(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_bajar_reintenta_cortes_pero_no_un_404(tmp_path, monkeypatch):
    monkeypatch.setattr(descargar.time, "sleep", lambda s: None)
    destino = tmp_path / "pbp_2027.parquet"
    intentos = []

    def urlopen_inestable(req, timeout):
        intentos.append(req.get_header("User-agent"))
        if len(intentos) < 3:
            raise OSError("corte de red")
        return Respuesta(b"datos")

    monkeypatch.setattr(descargar.urllib.request, "urlopen", urlopen_inestable)
    descargar.bajar("https://ejemplo/x.parquet", destino)
    assert len(intentos) == 3 and "nba-lab" in intentos[0]
    assert destino.with_name(destino.name + ".tmp").read_bytes() == b"datos"

    intentos.clear()

    def urlopen_404(req, timeout):
        intentos.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(descargar.urllib.request, "urlopen", urlopen_404)
    with pytest.raises(urllib.error.HTTPError):
        descargar.bajar("https://ejemplo/x.parquet", destino)
    assert intentos == [1] and not destino.with_name(destino.name + ".tmp").exists()
