"""Configuración del servicio leída de variables de entorno (archivo .env en la raíz)."""
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from src.config import MODELO, RAIZ

load_dotenv(RAIZ / ".env")
log = logging.getLogger("pqrs-bot")


@dataclass(frozen=True)
class Config:
    # WhatsApp Cloud API (Meta for Developers → tu app → WhatsApp → Configuración de la API)
    wa_token: str = field(default_factory=lambda: os.getenv("WA_TOKEN", "").strip())
    phone_number_id: str = field(default_factory=lambda: os.getenv("PHONE_NUMBER_ID", "").strip())
    verify_token: str = field(default_factory=lambda: os.getenv("VERIFY_TOKEN", "").strip())
    app_secret: str = field(default_factory=lambda: os.getenv("APP_SECRET", "").strip())
    graph_version: str = field(default_factory=lambda: os.getenv("GRAPH_VERSION", "v23.0").strip())
    # Servicio
    admin_token: str = field(default_factory=lambda: os.getenv("ADMIN_TOKEN", "").strip())
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", str(RAIZ / "data" / "pqrs.db"))))
    # M3 si está vacía. Una ruta relativa se toma desde la raíz del proyecto (por ejemplo models/beto/modelo_beto.joblib)
    modelo_path: Path = field(default_factory=lambda: RAIZ / (os.getenv("MODELO_PATH", "").strip() or MODELO))
    minutos_sesion: int = field(default_factory=lambda: int(os.getenv("MINUTOS_SESION", "30")))
        # Números que pueden usar #nuevo (formato 57XXXXXXXXXX, separados por coma)
    admins_wa: frozenset = field(default_factory=lambda: frozenset(
        "".join(c for c in n if c.isdigit()) for n in os.getenv("ADMIN_WA", "").split(",") if n.strip()))

    # Inactividad: aviso "¿sigues ahí?" a los MINUTOS_AVISO; cierre a los MINUTOS_SESION
    minutos_aviso: int = field(default_factory=lambda: int(os.getenv("MINUTOS_AVISO", "").strip() or "10"))
    segundos_revision: int = 60          # cada cuánto se revisan las conversaciones inactivas
    # Traductor wayuunaiki → español (app/traductor_wayuu.py): se usa si el modelo está en models/traductor_wayuu/
    usar_traductor: bool = field(default_factory=lambda: os.getenv("USAR_TRADUCTOR_WAYUU", "1").strip() != "0")
    # Pedir la autorización de tratamiento de datos antes de atender (solo se desactiva en pruebas)
    exigir_consentimiento: bool = True

    def advertencias(self):
        faltan = [n for n, v in [("WA_TOKEN", self.wa_token), ("PHONE_NUMBER_ID", self.phone_number_id),
                                 ("VERIFY_TOKEN", self.verify_token)] if not v]
        if faltan:
            log.warning("Faltan variables de WhatsApp: %s. El bot no podrá enviar mensajes.", ", ".join(faltan))
        if not self.app_secret:
            log.warning("APP_SECRET vacío: NO se verifica la firma de Meta (solo aceptable en pruebas locales).")
        if not self.admin_token:
            log.warning("ADMIN_TOKEN vacío: los endpoints /api/pqrs quedan deshabilitados.")
