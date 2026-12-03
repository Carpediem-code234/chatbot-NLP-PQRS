"""Servidor de desarrollo (app/desarrollo.py): vigila el .env y no lo carga en el proceso que reinicia."""
import os
import subprocess
import sys

import uvicorn

from app import desarrollo
from src.config import RAIZ


def test_un_cambio_en_el_env_pide_reinicio(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("A=1\n")
    monkeypatch.setattr(desarrollo, "ENV", env)
    (tmp_path / "codigo").mkdir()
    config = uvicorn.Config("app.main:app", reload=True, reload_dirs=[str(tmp_path / "codigo")], reload_delay=0.01)
    r = desarrollo.Recarga(config, target=lambda s: None, sockets=[])
    assert r.should_restart() is None and r.should_restart() is None
    fecha = env.stat().st_mtime + 5
    os.utime(env, (fecha, fecha))
    assert r.should_restart() == [env]


def test_el_proceso_que_reinicia_no_carga_el_env():
    """Si cargara el .env, cada reinicio heredaría los valores viejos (load_dotenv no pisa los que ya existen)."""
    codigo = "import sys, app.desarrollo; sys.exit('app.config' in sys.modules or 'dotenv' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ).returncode == 0
