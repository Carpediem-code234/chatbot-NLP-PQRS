"""Servidor para desarrollo: se reinicia solo al guardar un .py de app/ o src/, o al cambiar el .env.

    python -m app.desarrollo                                  # http://127.0.0.1:8000
    DB_PATH=data/pqrs_prueba.db python -m app.desarrollo      # con la base de pruebas

`uvicorn --reload` solo vigila archivos .py (salvo que se instale watchfiles), así que no nota un WA_TOKEN nuevo.

Solo para desarrollo: cada reinicio tarda unos segundos y corta un reentrenamiento de #nuevo que esté en curso. En un
despliegue real se usa uvicorn sin recarga (docs/DESPLIEGUE_WHATSAPP.md).
"""
from pathlib import Path

import uvicorn
from uvicorn.supervisors.statreload import StatReload

RAIZ = Path(__file__).resolve().parents[1]
ENV = RAIZ / ".env"

# No importar aquí app.config: cargaría el .env en este proceso y los reinicios heredarían los valores viejos.


class Recarga(StatReload):
    def iter_py_files(self):
        yield from super().iter_py_files()
        yield ENV                       # solo se mira su fecha de modificación


def main(host: str = "127.0.0.1", puerto: int = 8000):
    config = uvicorn.Config("app.main:app", host=host, port=puerto, reload=True,
                            reload_dirs=[str(RAIZ / "app"), str(RAIZ / "src")])
    Recarga(config, target=uvicorn.Server(config).run, sockets=[config.bind_socket()]).run()


if __name__ == "__main__":
    main()
