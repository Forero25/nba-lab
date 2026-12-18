"""Prueba de humo de la app de Shiny: la arranca con los resultados publicados, la abre en un navegador sin
pantalla, recorre cada pestaña y falla si alguna salida muestra un error o el servidor escribe un Traceback.

La app se despliega desde main en Posit Connect Cloud y lee resultados/ y publicado/, que el flujo de análisis
reescribe solo. Si un cambio en esos archivos (una clave renombrada, una columna que falta) rompe una gráfica,
el error solo aparece en la app en línea; esta prueba lo detecta antes.

Uso: python tests/humo_app.py  (requiere las dependencias de requirements.txt y playwright con Chromium)
"""
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

RAIZ = pathlib.Path(__file__).resolve().parents[1]
PUERTO = int(os.environ.get("PUERTO_APP", "8765"))
URL = f"http://127.0.0.1:{PUERTO}"
# Intérprete con shiny instalado (por defecto, el mismo que corre la prueba).
PYTHON_APP = os.environ.get("PYTHON_APP", sys.executable)

ESPERAR_INACTIVA = "() => !document.documentElement.classList.contains('shiny-busy')"
# Salidas con error de verdad; las de validación (req/validate) son mensajes previstos para el usuario.
ERRORES = ".shiny-output-error:not(.shiny-output-error-validation)"
# Las gráficas de shinywidgets se dibujan en el navegador después de que el servidor queda inactivo: se espera a que
# cada contenedor de la pestaña tenga su gráfica o un error. Uno que siga vacío al final también es una falla.
GRAFICAS = ".tab-content > .tab-pane.active .shiny-ipywidget-output"
TODAS_DIBUJADAS = f"""() => [...document.querySelectorAll('{GRAFICAS}')]
    .every(e => e.querySelector('.js-plotly-plot') || e.classList.contains('shiny-output-error'))"""


def esperar_servidor(proceso, segundos=90):
    for _ in range(segundos):
        if proceso.poll() is not None:
            raise SystemExit("la app terminó antes de responder")
        try:
            urllib.request.urlopen(URL, timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"la app no respondió en {segundos} s")


def recorrer(pagina):
    """Abre cada pestaña de la barra y devuelve [(pestaña, errores, gráficas dibujadas, gráficas esperadas)]."""
    pagina.goto(URL)
    pagina.wait_for_selector(".navbar .nav-link")
    pagina.wait_for_function(ESPERAR_INACTIVA, timeout=120_000)
    resultado = []
    for i in range(pagina.locator(".navbar .nav-link[data-bs-toggle='tab']").count()):
        enlace = pagina.locator(".navbar .nav-link[data-bs-toggle='tab']").nth(i)
        nombre = enlace.inner_text().strip()
        enlace.click()
        pagina.wait_for_timeout(1500)  # deja que el servidor reciba el cambio de pestaña y empiece a calcular
        pagina.wait_for_function(ESPERAR_INACTIVA, timeout=120_000)
        try:
            pagina.wait_for_function(TODAS_DIBUJADAS, timeout=60_000)
        except Exception:  # noqa: BLE001 - se reporta abajo como gráficas sin dibujar
            pass
        panel = pagina.locator(".tab-content > .tab-pane.active")
        errores = [e.inner_text()[:200] for e in panel.locator(ERRORES).all()]
        esperadas = panel.locator(".shiny-ipywidget-output").count()
        dibujadas = panel.locator(".shiny-ipywidget-output .js-plotly-plot").count()
        resultado.append((nombre, errores, dibujadas, esperadas))
    return resultado


def main():
    registro = open(RAIZ / "app_humo.log", "w")
    proceso = subprocess.Popen([PYTHON_APP, "-m", "shiny", "run", "app.py", "--port", str(PUERTO)],
                               cwd=RAIZ, stdout=registro, stderr=subprocess.STDOUT)
    try:
        esperar_servidor(proceso)
        with sync_playwright() as p:
            navegador = p.chromium.launch()
            pagina = navegador.new_page()
            errores_js = []
            pagina.on("pageerror", lambda e: errores_js.append(str(e)))
            pestañas = recorrer(pagina)
            navegador.close()
    finally:
        proceso.terminate()
        proceso.wait(timeout=30)
        registro.close()
    log = (RAIZ / "app_humo.log").read_text()
    fallas = []
    for nombre, errores, dibujadas, esperadas in pestañas:
        print(f"{nombre}: {dibujadas} de {esperadas} gráficas, {len(errores)} errores")
        fallas += [f"{nombre}: {e}" for e in errores]
        if dibujadas + len(errores) < esperadas:
            fallas.append(f"{nombre}: {esperadas - dibujadas} gráficas sin dibujar")
    if not pestañas:
        fallas.append("no se encontró ninguna pestaña")
    if "Traceback" in log:
        fallas.append("el servidor escribió un Traceback:\n" + log[log.index("Traceback"):][:3000])
    fallas += [f"error de JavaScript: {e}" for e in errores_js]
    if fallas:
        raise SystemExit("La app falló:\n" + "\n".join(fallas))
    print("app en orden")


if __name__ == "__main__":
    main()
