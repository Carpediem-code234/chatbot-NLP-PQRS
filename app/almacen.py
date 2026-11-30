"""Persistencia en SQLite: PQRS radicadas, estado de cada conversación y mensajes ya procesados."""
import json
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

ESTADOS_PQRS = ["radicada", "en_tramite", "respondida", "cerrada", "anulada"]
ANULABLES = ("radicada", "en_tramite")          # el usuario puede desistir mientras no haya respuesta

ESQUEMA = """
CREATE TABLE IF NOT EXISTS pqrs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    radicado    TEXT UNIQUE,
    telefono    TEXT NOT NULL,
    tipo        TEXT NOT NULL,
    intencion   TEXT,
    descripcion TEXT NOT NULL,
    traduccion  TEXT,                   -- si el mensaje estaba en wayuunaiki: su traducción automática al español
    documento   TEXT,
    confianza   REAL,
    origen      TEXT NOT NULL,          -- modelo | menu (el usuario eligió el tipo)
    estado      TEXT NOT NULL DEFAULT 'radicada',
    respuesta   TEXT,
    creado      TEXT NOT NULL,
    actualizado TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversaciones (
    telefono    TEXT PRIMARY KEY,
    estado      TEXT NOT NULL,
    datos       TEXT NOT NULL DEFAULT '{}',
    actualizado TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mensajes_procesados (
    id          TEXT PRIMARY KEY,
    recibido    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consentimientos (     -- historial: nunca se borra, sirve de prueba de la autorización
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    telefono    TEXT NOT NULL,
    decision    TEXT NOT NULL,          -- acepta | rechaza | revoca
    version     TEXT NOT NULL,          -- versión del texto que se le mostró
    creado      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usuarios (            -- preferencias del usuario
    telefono    TEXT PRIMARY KEY,
    idioma      TEXT NOT NULL,          -- es | way
    actualizado TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eventos (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    telefono    TEXT,
    tipo        TEXT NOT NULL,          -- urgencia | agente | audio | ...
    detalle     TEXT,
    creado      TEXT NOT NULL
);
"""


def ahora() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Almacen:
    def __init__(self, ruta: Path | str):
        self.ruta = str(ruta)
        if self.ruta != ":memory:":
            Path(self.ruta).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.cx = sqlite3.connect(self.ruta, check_same_thread=False)
        self.cx.row_factory = sqlite3.Row
        self.cx.executescript(ESQUEMA)
        columnas = {r["name"] for r in self.cx.execute("PRAGMA table_info(pqrs)")}
        if "traduccion" not in columnas:              # bases creadas antes del traductor
            with self.cx:
                self.cx.execute("ALTER TABLE pqrs ADD COLUMN traduccion TEXT")

    # ── deduplicación de mensajes (Meta puede reenviar el mismo webhook) ─────────
    def marcar_procesado(self, msg_id: str) -> bool:
        """True si el mensaje es nuevo; False si ya se había procesado."""
        with self._lock, self.cx:
            try:
                self.cx.execute("INSERT INTO mensajes_procesados VALUES (?, ?)", (msg_id, ahora()))
                return True
            except sqlite3.IntegrityError:
                return False

    def limpiar_procesados(self, dias: int = 7):
        limite = (datetime.now() - timedelta(days=dias)).isoformat(timespec="seconds")
        with self._lock, self.cx:
            self.cx.execute("DELETE FROM mensajes_procesados WHERE recibido < ?", (limite,))

    # ── estado de la conversación ────────────────────────────────────────────────
    def leer_conversacion(self, telefono: str, minutos_sesion: int = 30):
        r = self.cx.execute("SELECT * FROM conversaciones WHERE telefono = ?", (telefono,)).fetchone()
        if not r:
            return "inicio", {}
        if datetime.fromisoformat(r["actualizado"]) < datetime.now() - timedelta(minutes=minutos_sesion):
            return "inicio", {}                      # sesión vencida: se empieza de nuevo
        return r["estado"], json.loads(r["datos"])

    def conversacion_vencida(self, telefono: str, minutos_sesion: int):
        """(estado, datos) si la conversación quedó a medias y venció; None si no."""
        r = self.cx.execute("SELECT * FROM conversaciones WHERE telefono = ?", (telefono,)).fetchone()
        if r and r["estado"] != "inicio" and \
                datetime.fromisoformat(r["actualizado"]) < datetime.now() - timedelta(minutes=minutos_sesion):
            return r["estado"], json.loads(r["datos"])
        return None

    def conversaciones_inactivas(self, minutos: int):
        """[(teléfono, estado, datos, minutos sin actividad)] de las conversaciones a medias."""
        limite = (datetime.now() - timedelta(minutes=minutos)).isoformat(timespec="seconds")
        filas = self.cx.execute("SELECT * FROM conversaciones WHERE estado != 'inicio' AND actualizado < ?",
                                (limite,)).fetchall()
        return [(r["telefono"], r["estado"], json.loads(r["datos"]),
                 (datetime.now() - datetime.fromisoformat(r["actualizado"])).total_seconds() / 60) for r in filas]

    def marcar_avisado(self, telefono: str):
        """Anota que ya se envió el aviso de inactividad, sin reiniciar el reloj de la conversación."""
        with self._lock, self.cx:
            r = self.cx.execute("SELECT datos FROM conversaciones WHERE telefono = ?", (telefono,)).fetchone()
            if r:
                datos = {**json.loads(r["datos"]), "avisado": True}
                self.cx.execute("UPDATE conversaciones SET datos = ? WHERE telefono = ?",
                                (json.dumps(datos, ensure_ascii=False), telefono))

    # ── idioma del usuario ───────────────────────────────────────────────────────
    def idioma(self, telefono: str) -> str | None:
        r = self.cx.execute("SELECT idioma FROM usuarios WHERE telefono = ?", (telefono,)).fetchone()
        return r["idioma"] if r else None

    def guardar_idioma(self, telefono: str, idioma: str):
        with self._lock, self.cx:
            self.cx.execute("INSERT INTO usuarios VALUES (?, ?, ?) ON CONFLICT(telefono) DO UPDATE SET "
                            "idioma = excluded.idioma, actualizado = excluded.actualizado", (telefono, idioma, ahora()))

    def guardar_conversacion(self, telefono: str, estado: str, datos: dict | None = None):
        with self._lock, self.cx:
            self.cx.execute("INSERT INTO conversaciones VALUES (?, ?, ?, ?) ON CONFLICT(telefono) DO UPDATE SET "
                            "estado = excluded.estado, datos = excluded.datos, actualizado = excluded.actualizado",
                            (telefono, estado, json.dumps(datos or {}, ensure_ascii=False), ahora()))

    # ── PQRS ─────────────────────────────────────────────────────────────────────
    def radicar(self, telefono, tipo, intencion, descripcion, documento, confianza, origen, traduccion=None) -> str:
        with self._lock, self.cx:
            cur = self.cx.execute(
                "INSERT INTO pqrs (telefono, tipo, intencion, descripcion, traduccion, documento, confianza, origen, "
                "creado, actualizado) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (telefono, tipo, intencion, descripcion, traduccion, documento, confianza, origen, ahora(), ahora()))
            radicado = f"PQRS-{datetime.now():%Y%m%d}-{cur.lastrowid:05d}"
            self.cx.execute("UPDATE pqrs SET radicado = ? WHERE id = ?", (radicado, cur.lastrowid))
        return radicado

    def buscar(self, radicado: str):
        r = self.cx.execute("SELECT * FROM pqrs WHERE radicado = ?", (radicado.upper(),)).fetchone()
        return dict(r) if r else None

    def pqrs_anulables(self, telefono: str):
        """PQRS del usuario que todavía se pueden anular, de la más reciente a la más antigua."""
        q = f"SELECT * FROM pqrs WHERE telefono = ? AND estado IN ({', '.join('?' * len(ANULABLES))}) ORDER BY id DESC"
        return [dict(r) for r in self.cx.execute(q, (telefono, *ANULABLES)).fetchall()]

    def listar(self, estado: str | None = None, tipo: str | None = None, limite: int = 100):
        q, p = "SELECT * FROM pqrs WHERE 1=1", []
        if estado:
            q += " AND estado = ?"; p.append(estado)
        if tipo:
            q += " AND tipo = ?"; p.append(tipo)
        q += " ORDER BY id DESC LIMIT ?"; p.append(limite)
        return [dict(r) for r in self.cx.execute(q, p).fetchall()]

    def actualizar(self, radicado: str, estado: str | None = None, respuesta: str | None = None):
        if estado and estado not in ESTADOS_PQRS:
            raise ValueError(f"estado inválido: {estado}")
        with self._lock, self.cx:
            cur = self.cx.execute("UPDATE pqrs SET estado = COALESCE(?, estado), respuesta = COALESCE(?, respuesta), "
                                  "actualizado = ? WHERE radicado = ?", (estado, respuesta, ahora(), radicado.upper()))
        return cur.rowcount > 0

    # ── autorización de tratamiento de datos ─────────────────────────────────────
    def registrar_consentimiento(self, telefono: str, decision: str, version: str):
        if decision not in ("acepta", "rechaza", "revoca"):
            raise ValueError(f"decisión inválida: {decision}")
        with self._lock, self.cx:
            self.cx.execute("INSERT INTO consentimientos (telefono, decision, version, creado) VALUES (?, ?, ?, ?)",
                            (telefono, decision, version, ahora()))

    def consentimiento_vigente(self, telefono: str, version: str) -> bool:
        """True si la última decisión del usuario es aceptar esta versión del texto."""
        r = self.cx.execute("SELECT decision, version FROM consentimientos WHERE telefono = ? ORDER BY id DESC LIMIT 1",
                            (telefono,)).fetchone()
        return bool(r) and r["decision"] == "acepta" and r["version"] == version

    def listar_consentimientos(self, telefono: str | None = None, limite: int = 100):
        q, p = "SELECT * FROM consentimientos", []
        if telefono:
            q += " WHERE telefono = ?"; p.append(telefono)
        q += " ORDER BY id DESC LIMIT ?"; p.append(limite)
        return [dict(r) for r in self.cx.execute(q, p).fetchall()]

    # ── eventos (urgencias, solicitudes de agente, audios) ───────────────────────
    def registrar_evento(self, telefono, tipo, detalle=None):
        with self._lock, self.cx:
            self.cx.execute("INSERT INTO eventos (telefono, tipo, detalle, creado) VALUES (?, ?, ?, ?)",
                            (telefono, tipo, detalle, ahora()))

    def listar_eventos(self, tipo: str | None = None, limite: int = 100):
        q, p = "SELECT * FROM eventos", []
        if tipo:
            q += " WHERE tipo = ?"; p.append(tipo)
        q += " ORDER BY id DESC LIMIT ?"; p.append(limite)
        return [dict(r) for r in self.cx.execute(q, p).fetchall()]

    def resumen(self):
        porta = lambda col: {r[0]: r[1] for r in self.cx.execute(f"SELECT {col}, COUNT(*) FROM pqrs GROUP BY {col}")}
        ev = {r[0]: r[1] for r in self.cx.execute("SELECT tipo, COUNT(*) FROM eventos GROUP BY tipo")}
        return {"por_tipo": porta("tipo"), "por_estado": porta("estado"), "eventos": ev}
