"""Mide el rendimiento del chatbot de punta a punta con conversaciones de prueba.

Cada mensaje de `data/conversaciones_prueba.json` entra por el **webhook real** (con firma HMAC), pasa por las
reglas de seguridad, el modelo y el diálogo, y la respuesta se captura con un WhatsApp simulado.
No envía nada a Meta, no usa las credenciales del .env y no toca `data/pqrs.db` ni `models/`.

Mide:
  1. El modelo: exactitud y F1-macro del tipo de PQRS, matriz de confusión e intención (informativa).
  2. La decisión del bot (regla R2): cuántos mensajes confirma bien, cuántos confirma mal (error con
     confianza ≥ τ), cuántos manda al menú y cuántos descarta como si no fueran PQRS.
  3. La seguridad: urgencias y peticiones de agente detectadas, y falsas alarmas.
  4. Las conversaciones completas: cuántas terminan como se espera y con cuántos mensajes.
  5. El tiempo de respuesta local (sin la red de Meta).

Uso:
    python -m src.probar_conversaciones
    python -m src.probar_conversaciones --modelo models/otro.joblib --salida results/conversaciones
"""
import argparse
import hashlib
import hmac
import json
import logging
import re
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from app import mensajes as M
from app.config import Config
from app.main import crear_app
from src.config import DATASET_PQRS, MODELO, RAIZ, TEST_EXTERNO
from src.preprocesamiento import normalizar

CASOS = RAIZ / "data" / "conversaciones_prueba.json"
SALIDA = RAIZ / "results" / "conversaciones"
SECRETO = "secreto-solo-para-pruebas"
TIPOS = ["Peticion", "Queja", "Reclamo", "Sugerencia", "Otro"]
PQRS = TIPOS[:4]
OPCION = {"Peticion": "1", "Queja": "2", "Reclamo": "3", "Sugerencia": "4"}
PALABRA = {"Peticion": "pedir", "Queja": "queja", "Reclamo": "reclamo", "Sugerencia": "sugerencia"}
INICIO_CONFIRMAR = M.CONFIRMAR.split("{")[0]                     # "Entendí que es "
TIPO_POR_NOMBRE = {v: k for k, v in M.NOMBRE_TIPO.items()}
TIPO_POR_CORTO = {v: k for k, v in M.TIPO_CORTO.items()}
RADICADO_RE = re.compile(r"PQRS-\d{8}-\d{5}")
ACEPTABLE_OTRO = {"saludo": {"bienvenida", "bienvenida_way"}, "agradecimiento": {"agradecimiento"},
                  "felicitacion": {"agradecimiento"}, "fuera_de_dominio": {"fuera_de_alcance"}}
DESCARTES = {"bienvenida", "bienvenida_way", "agradecimiento", "fuera_de_alcance", "sin_contenido"}


# ── Simulación ─────────────────────────────────────────────────────────────────────────────────────
class WhatsAppSimulado:
    def __init__(self):
        self.enviados = []

    async def enviar_texto(self, tel, cuerpo):
        self.enviados.append((tel, cuerpo))
        return True

    async def marcar_leido(self, msg_id):
        pass


def clasificar(respuestas: list[str]) -> str:
    """Traduce las respuestas del bot a una acción comparable."""
    if respuestas and respuestas[0] == M.CONSENTIMIENTO_ACEPTADO:     # aceptó: importa lo que vino después
        return "aceptado:" + (clasificar(respuestas[1:]) if len(respuestas) > 1 else "nada")
    t = "\n".join(respuestas)
    if M.URGENCIA in t:
        return "urgencia"
    if M.CONSENTIMIENTO_REVOCADO in t:
        return "consentimiento_revocado"
    if M.CONSENTIMIENTO_RECHAZADO in t:
        return "consentimiento_rechazado"
    if M.CONSENTIMIENTO_COMPLETO in t:
        return "consentimiento_completo"
    if M.CONSENTIMIENTO in t:
        return "consentimiento"
    if "¿Seguro que quieres anular" in t:
        return "anular_confirmar"
    if t.startswith("Listo, anulé"):
        return "anulada"
    if M.ANULAR_NO in t:
        return "anular_no"
    if M.SIN_PQRS_ANULABLES in t:
        return "sin_anulables"
    if "¿Cuál solicitud quieres anular?" in t or M.ANULAR_CUAL_ESCRIBIR in t:
        return "anular_cual"
    m = re.search(r"Antes de irte registré tu (\w+)", t)
    if m:
        return "despedida_radicado:" + TIPO_POR_CORTO.get(m.group(1), "?")
    if M.DESPEDIDA_SIN_RADICAR in t:
        return "despedida_sin_radicar"
    if M.DESPEDIDA in t:
        return "despedida"
    if M.PEDIR_MAS_DETALLE in t:
        return "pedir_mas_detalle"
    if M.AGENTE in t:
        return "agente"
    if M.CANCELADO in t:
        return "cancelado"
    if M.OPCION_INVALIDA in t:
        return "opcion_invalida"
    if M.MENU in t:
        return "menu"
    if INICIO_CONFIRMAR in t:
        return "confirmar:" + next((tipo for nombre, tipo in TIPO_POR_NOMBRE.items() if nombre in t), "?")
    if M.PEDIR_DESCRIPCION in t:
        return "pedir_descripcion"
    if M.PEDIR_DOCUMENTO in t:
        return "pedir_documento"
    if M.DOCUMENTO_INVALIDO in t:
        return "documento_invalido"
    m = re.search(r"Registramos tu (\w+)", t)
    if m:
        return "radicado:" + TIPO_POR_CORTO.get(m.group(1), "?")
    if M.PEDIR_RADICADO in t:
        return "pedir_radicado"
    if "No encontré el radicado" in t:
        return "no_encontrado"
    if "\nEstado: " in t:
        return "estado"
    if M.BIENVENIDA_WAY in t:
        return "bienvenida_way"
    if M.BIENVENIDA in t:
        return "bienvenida"
    if M.MENU_PRINCIPAL in t:
        return "menu_principal"
    if M.ALGO_MAS in t:
        return "algo_mas"
    if M.AGRADECIMIENTO in t:
        return "agradecimiento"
    if M.FUERA_DE_ALCANCE in t:
        return "fuera_de_alcance"
    if M.SIN_CONTENIDO in t:
        return "sin_contenido"
    return "otro"


class Bot:
    """Envía mensajes firmados al webhook y devuelve lo que el bot respondió a ese teléfono."""

    def __init__(self, cliente: TestClient, wa: WhatsAppSimulado):
        self.c, self.wa, self.n = cliente, wa, 0

    def dar_consentimiento(self, tel: str):
        """Registra la autorización de datos para medir el resto del bot sin el paso del consentimiento."""
        self.c.app.state.db.registrar_consentimiento(tel, "acepta", M.VERSION_CONSENTIMIENTO)

    def enviar(self, tel: str, texto: str):
        self.n += 1
        payload = {"object": "whatsapp_business_account", "entry": [{"id": "1", "changes": [{
            "field": "messages", "value": {"messaging_product": "whatsapp", "metadata": {"phone_number_id": "1"},
                                           "messages": [{"from": tel, "id": f"wamid.prueba.{self.n}",
                                                         "timestamp": "1", "type": "text",
                                                         "text": {"body": texto}}]}}]}]}
        cuerpo = json.dumps(payload).encode()
        firma = "sha256=" + hmac.new(SECRETO.encode(), cuerpo, hashlib.sha256).hexdigest()
        antes = len(self.wa.enviados)
        t0 = time.perf_counter()
        r = self.c.post("/webhook", content=cuerpo,
                        headers={"X-Hub-Signature-256": firma, "Content-Type": "application/json"})
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"El webhook respondió {r.status_code}: {r.text[:200]}")
        return [c for t, c in self.wa.enviados[antes:] if t == tel], ms


# ── 1-3. Mensajes sueltos ──────────────────────────────────────────────────────────────────────────
def esperado_de(m: dict) -> set:
    if m.get("espera"):
        return {m["espera"]}
    if m["tipo"] in PQRS:
        return {"pedir_radicado"} if m["intencion"] == "consultar_estado" else {f"confirmar:{m['tipo']}"}
    return ACEPTABLE_OTRO.get(m["intencion"], {"fuera_de_alcance"})


def resultado_de(m: dict, accion: str) -> str:
    esperado = esperado_de(m)
    if accion in esperado:
        return "correcto"
    if m.get("espera"):                                   # urgencia / agente no detectados
        return "no_detectado"
    if accion in ("urgencia", "agente"):
        return "falsa_alarma"
    if m["tipo"] in PQRS:
        if accion == "menu":
            return "menu"
        if accion.startswith("confirmar:") or accion == "pedir_radicado":
            return "confirma_mal"
        if accion in DESCARTES:
            return "descartado"
    return "incorrecto"


def probar_mensajes(bot: Bot, modelo, mensajes: list[dict]) -> pd.DataFrame:
    filas = []
    for i, m in enumerate(mensajes):
        tel = f"57300900{i:04d}"
        bot.dar_consentimiento(tel)
        t0 = time.perf_counter()
        pred = modelo.predecir(m["texto"])
        ms_modelo = (time.perf_counter() - t0) * 1000
        respuestas, ms = bot.enviar(tel, m["texto"])
        accion = clasificar(respuestas)
        filas.append({"id": m["id"], "estilo": m["estilo"], "texto": m["texto"],
                      "tipo_real": m["tipo"], "tipo_pred": pred["tipo"], "confianza": round(pred["confianza"], 3),
                      "intencion_real": m["intencion"], "intencion_pred": pred["intencion"],
                      "accion": accion, "accion_esperada": "|".join(sorted(esperado_de(m))),
                      "resultado": resultado_de(m, accion), "ms_webhook": round(ms, 1),
                      "ms_modelo": round(ms_modelo, 1)})
    return pd.DataFrame(filas)


# ── 4. Conversaciones completas ────────────────────────────────────────────────────────────────────
class Conversacion:
    def __init__(self, bot: Bot, tel: str):
        self.bot, self.tel = bot, tel
        self.pregunta = None          # última pregunta abierta del bot: "confirmar:<Tipo>" o "menu"
        self.radicado = None
        self.turnos, self.ms, self.transcripcion = 0, [], []

    def turno(self, texto: str) -> str:
        respuestas, ms = self.bot.enviar(self.tel, texto)
        self.turnos += 1
        self.ms.append(ms)
        accion = clasificar(respuestas)
        unido = "\n".join(respuestas)
        base = accion.removeprefix("aceptado:")
        if base.startswith("confirmar:") or base == "menu":
            self.pregunta = base
        elif accion == "opcion_invalida" and M.MENU in unido:
            self.pregunta = "menu"
        elif accion not in ("opcion_invalida", "urgencia"):
            self.pregunta = None
        m = RADICADO_RE.search(unido)
        if accion.startswith("radicado:") and m:
            self.radicado = m.group(0)
        self.transcripcion.append(f"👤 {texto}\n🤖 [{accion}] " + unido.replace("\n", " ⏎ ")[:160])
        return accion

    def resolver_tipo(self, tipo: str, modo: str = "numero"):
        """Se comporta como un usuario que sabe qué quiere radicar: confirma si el bot acertó;
        si no, dice que no y elige en el menú. Termina cuando el bot pide el documento."""
        for _ in range(4):
            if self.pregunta and self.pregunta.startswith("confirmar:"):
                texto = ("aa" if modo == "aa" else "1") if self.pregunta == f"confirmar:{tipo}" else "2"
            elif self.pregunta == "menu":
                texto = PALABRA[tipo] if modo == "palabra" else OPCION[tipo]
            else:
                return False, f"el bot no dejó una pregunta abierta para elegir {tipo}"
            if self.turno(texto) == "pedir_documento":
                return True, ""
        return False, "no llegó a pedir el documento"


def probar_conversaciones(bot: Bot, conversaciones: list[dict]) -> pd.DataFrame:
    radicados, filas = {}, []
    for i, conv in enumerate(conversaciones):
        c = Conversacion(bot, f"57300910{i:04d}")
        if not conv.get("sin_consentimiento"):
            bot.dar_consentimiento(c.tel)
        exito, fallo = True, ""
        for n, paso in enumerate(conv["pasos"], 1):
            if "resolver_tipo" in paso:
                ok, motivo = c.resolver_tipo(paso["resolver_tipo"], paso.get("modo", "numero"))
                if not ok:
                    exito, fallo = False, f"paso {n}: {motivo}"
                    break
                continue
            texto = paso["usuario"].replace("{radicado}", c.radicado or "PQRS-00000000-00000")
            texto = re.sub(r"\{radicado_de:(\w+)\}", lambda m: radicados.get(m.group(1), "PQRS-00000000-00000"), texto)
            accion = c.turno(texto)
            if paso.get("espera") and accion not in paso["espera"]:
                exito, fallo = False, f"paso {n}: esperaba {'/'.join(paso['espera'])} y obtuvo {accion}"
                break
        if c.radicado:
            radicados[conv["id"]] = c.radicado
        filas.append({"id": conv["id"], "descripcion": conv["descripcion"], "exito": exito, "fallo": fallo,
                      "mensajes_usuario": c.turnos, "ms_promedio": round(statistics.mean(c.ms), 1) if c.ms else None,
                      "transcripcion": "\n".join(c.transcripcion)})
    return pd.DataFrame(filas)


# ── Resumen ────────────────────────────────────────────────────────────────────────────────────────
def pct(a, b):
    return f"{100 * a / b:.1f} %".replace(".", ",") if b else "—"


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def percentil(valores, p):
    v = sorted(valores)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def contaminacion(dm: pd.DataFrame) -> dict:
    """Ids de los mensajes de prueba que coinciden exactamente (tras normalizar) con datos de entrenamiento."""
    out = {}
    for nombre, ruta in (("dataset", DATASET_PQRS), ("test_externo", TEST_EXTERNO)):
        if ruta.exists():
            vistos = {normalizar(t) for t in pd.read_csv(ruta, keep_default_na=False).texto}
            out[nombre] = [i for i, t in zip(dm.id, dm.texto) if normalizar(t) in vistos]
    return out


def resumir(dm: pd.DataFrame, dc: pd.DataFrame, modelo, ruta_modelo: Path) -> tuple[str, dict]:
    con_tipo = dm[dm.tipo_real.notna()]
    pqrs = dm[dm.tipo_real.isin(PQRS)]
    rep = classification_report(con_tipo.tipo_real, con_tipo.tipo_pred, labels=TIPOS, output_dict=True, zero_division=0)
    cm = confusion_matrix(con_tipo.tipo_real, con_tipo.tipo_pred, labels=TIPOS)
    clases_int = set(map(str, modelo.m_int.classes_))
    con_int = con_tipo[con_tipo.intencion_real.isin(clases_int)]
    r = pqrs.resultado.value_counts()
    decididos = r.get("correcto", 0) + r.get("confirma_mal", 0)
    urg, age = dm[dm.estilo == "urgencia"], dm[dm.estilo == "agente"]
    normales = dm[~dm.estilo.isin(["urgencia", "agente"])]
    falsas = normales[normales.accion.isin(["urgencia", "agente"])]
    otros = dm[dm.tipo_real == "Otro"]
    cont = contaminacion(dm)

    datos = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": {"archivo": str(ruta_modelo), "modificado": datetime.fromtimestamp(ruta_modelo.stat().st_mtime).isoformat(timespec="minutes"),
                   "sha256": hashlib.sha256(ruta_modelo.read_bytes()).hexdigest()[:12], "tau": modelo.tau, "en_el_bot": modelo.nombre,
                   "intenciones_del_modelo": len(clases_int)},
        "n_mensajes": len(dm), "n_conversaciones": len(dc), "contaminacion_exacta": cont,
        "modelo_tipo": {"n": len(con_tipo), "exactitud": accuracy_score(con_tipo.tipo_real, con_tipo.tipo_pred),
                        "f1_macro": f1_score(con_tipo.tipo_real, con_tipo.tipo_pred, labels=TIPOS, average="macro", zero_division=0),
                        "por_clase": {t: {k: rep[t][k] for k in ("precision", "recall", "f1-score", "support")} for t in TIPOS},
                        "matriz_confusion": {"etiquetas": TIPOS, "valores": cm.tolist()}},
        "modelo_intencion": {"n_evaluables": len(con_int),
                             "exactitud": accuracy_score(con_int.intencion_real, con_int.intencion_pred) if len(con_int) else None,
                             "intenciones_de_prueba_que_el_modelo_no_conoce": sorted(set(con_tipo.intencion_real) - clases_int)},
        "bot_pqrs": {"n": len(pqrs), **{k: int(v) for k, v in r.items()},
                     "cobertura": decididos / len(pqrs) if len(pqrs) else None,
                     "exactitud_en_decididos": r.get("correcto", 0) / decididos if decididos else None},
        "bot_otro": {"n": len(otros), "correctos": int((otros.resultado == "correcto").sum())},
        "seguridad": {"urgencias": [int((urg.resultado == "correcto").sum()), len(urg)],
                      "agente": [int((age.resultado == "correcto").sum()), len(age)],
                      "falsas_alarmas": [len(falsas), len(normales)]},
        "conversaciones": {"exitosas": int(dc.exito.sum()), "total": len(dc),
                           "mensajes_promedio_exitosas": float(dc[dc.exito].mensajes_usuario.mean()) if dc.exito.any() else None},
        "latencia_ms": {"webhook_p50": percentil(list(dm.ms_webhook), 50), "webhook_p95": percentil(list(dm.ms_webhook), 95),
                        "webhook_max": max(dm.ms_webhook), "modelo_p50": percentil(list(dm.ms_modelo), 50),
                        "modelo_p95": percentil(list(dm.ms_modelo), 95)},
    }

    L = [f"# Rendimiento del chatbot con conversaciones de prueba",
         "",
         f"Ejecutado el {datos['fecha'].replace('T', ' ')} con `python -m src.probar_conversaciones`.",
         "",
         "| Aspecto | Valor |", "|---|---|",
         f"| Modelo | `{ruta_modelo.name}` · modificado {datos['modelo']['modificado'].replace('T', ' ')} · sha256 `{datos['modelo']['sha256']}` |",
         f"| τ del modelo | {num(modelo.tau, 2)} |",
         f"| Intenciones que conoce el modelo | {len(clases_int)} |",
         f"| Casos | {len(dm)} mensajes sueltos y {len(dc)} conversaciones (`{CASOS.relative_to(RAIZ)}`) |",
         "| Coincidencias exactas con datos de entrenamiento | "
         + " · ".join(f"{k}: {len(v)} ({', '.join(v) if v else 'ninguna'})" for k, v in cont.items()) + " |",
         "",
         "> **Cómo leerlo.** Los mensajes los escribió una sola persona, no son de usuarios reales, y son pocos "
         f"({len(con_tipo)} con tipo). Sirven para comparar versiones del bot con el mismo protocolo y para encontrar "
         "fallos concretos; no sustituyen una prueba con usuarios. No se deben usar para entrenar ni para ajustar τ.",
         "",
         "## 1. Modelo: tipo de PQRS",
         "",
         f"Sobre {len(con_tipo)} mensajes con tipo: **exactitud {pct((con_tipo.tipo_real == con_tipo.tipo_pred).sum(), len(con_tipo))}** · "
         f"**F1-macro {num(datos['modelo_tipo']['f1_macro'])}**.",
         "",
         "| Tipo | Precisión | Exhaustividad | F1 | Casos |", "|---|---|---|---|---|"]
    for t in TIPOS:
        c = rep[t]
        L.append(f"| {t} | {num(c['precision'])} | {num(c['recall'])} | {num(c['f1-score'])} | {int(c['support'])} |")
    L += ["", "**Matriz de confusión** (filas = real, columnas = predicho):", "",
          "| Real \\ Predicho | " + " | ".join(TIPOS) + " |", "|---|" + "---|" * len(TIPOS)]
    for t, fila in zip(TIPOS, cm):
        L.append(f"| {t} | " + " | ".join(str(v) for v in fila) + " |")
    ie = datos["modelo_intencion"]
    L += ["", f"**Intención (informativa):** exactitud {pct((con_int.intencion_real == con_int.intencion_pred).sum(), len(con_int))} "
          f"en {len(con_int)} mensajes cuya intención conoce el modelo."
          + (f" El modelo no conoce: {', '.join(ie['intenciones_de_prueba_que_el_modelo_no_conoce'])}." if ie["intenciones_de_prueba_que_el_modelo_no_conoce"] else ""),
          "",
          "## 2. Decisión del bot ante una PQRS (regla R2)",
          "",
          f"Sobre {len(pqrs)} mensajes que son peticiones, quejas, reclamos o sugerencias:",
          "",
          "| Qué hizo el bot | Mensajes | % | Lectura |", "|---|---|---|---|"]
    lectura = {"correcto": "Propuso el tipo correcto (o pidió el radicado en una consulta de estado)",
               "menu": "Dudó y mostró el menú: el usuario elige; seguro pero más lento",
               "confirma_mal": "**Propuso un tipo equivocado con confianza ≥ τ**: el usuario debe corregir",
               "descartado": "**Lo trató como saludo, agradecimiento o fuera de tema**: la PQRS no se inicia",
               "falsa_alarma": "Activó urgencia o agente sin motivo", "incorrecto": "Otra respuesta"}
    for k in ["correcto", "menu", "confirma_mal", "descartado", "falsa_alarma", "incorrecto"]:
        if r.get(k, 0):
            L.append(f"| {k} | {r[k]} | {pct(r[k], len(pqrs))} | {lectura[k]} |")
    L += ["", f"- **Cobertura** (decide sin menú): {pct(decididos, len(pqrs))}. "
          f"**Exactitud en lo que decide:** {pct(r.get('correcto', 0), decididos)}.",
          f"- Mensajes de tipo *Otro* con la respuesta adecuada: {datos['bot_otro']['correctos']} de {len(otros)}.",
          "",
          "**Por estilo de escritura** (mensajes con tipo):", "",
          "| Estilo | Casos | Modelo acierta el tipo | Bot responde lo esperado |", "|---|---|---|---|"]
    for estilo, g in con_tipo.groupby("estilo"):
        L.append(f"| {estilo} | {len(g)} | {pct((g.tipo_real == g.tipo_pred).sum(), len(g))} | {pct((g.resultado == 'correcto').sum(), len(g))} |")
    s = datos["seguridad"]
    L += ["", "## 3. Seguridad", "",
          f"- Urgencias detectadas: **{s['urgencias'][0]} de {s['urgencias'][1]}**.",
          f"- Peticiones de hablar con una persona detectadas: **{s['agente'][0]} de {s['agente'][1]}**.",
          f"- Falsas alarmas (urgencia o agente en mensajes normales): **{s['falsas_alarmas'][0]} de {s['falsas_alarmas'][1]}**.", ""]
    no_det = dm[dm.resultado == "no_detectado"]
    if len(no_det):
        L += ["No detectados:", ""] + [f"- {x.id} · \"{x.texto}\" → {x.accion}" for x in no_det.itertuples()] + [""]
    if len(falsas):
        L += ["Falsas alarmas:", ""] + [f"- {x.id} · \"{x.texto}\" → {x.accion}" for x in falsas.itertuples()] + [""]
    cv = datos["conversaciones"]
    L += ["## 4. Conversaciones completas", "",
          f"**{cv['exitosas']} de {cv['total']}** terminan como se espera"
          + (f"; las exitosas necesitan en promedio {num(cv['mensajes_promedio_exitosas'], 1)} mensajes del usuario." if cv["mensajes_promedio_exitosas"] else "."),
          "", "| Conversación | Resultado | Mensajes | Fallo |", "|---|---|---|---|"]
    for x in dc.itertuples():
        L.append(f"| {x.id} · {x.descripcion} | {'✅' if x.exito else '❌'} | {x.mensajes_usuario} | {x.fallo} |")
    lt = datos["latencia_ms"]
    L += ["", "## 5. Tiempo de respuesta (local, sin la red de Meta)", "",
          f"- Mensaje completo por el webhook: mediana **{num(lt['webhook_p50'], 0)} ms**, p95 {num(lt['webhook_p95'], 0)} ms, máximo {num(lt['webhook_max'], 0)} ms.",
          f"- Solo el modelo: mediana {num(lt['modelo_p50'], 1)} ms, p95 {num(lt['modelo_p95'], 1)} ms.",
          "", "## 6. Errores del modelo para revisar", "",
          "| Id | Mensaje | Real | Predicho | Confianza | Acción del bot |", "|---|---|---|---|---|---|"]
    for x in con_tipo[con_tipo.tipo_real != con_tipo.tipo_pred].sort_values("confianza", ascending=False).itertuples():
        L.append(f"| {x.id} | {x.texto} | {x.tipo_real} | {x.tipo_pred} | {num(x.confianza, 2)} | {x.accion} |")
    return "\n".join(L) + "\n", datos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modelo", type=Path, default=MODELO)
    ap.add_argument("--casos", type=Path, default=CASOS)
    ap.add_argument("--salida", type=Path, default=SALIDA)
    a = ap.parse_args()
    casos = json.loads(a.casos.read_text(encoding="utf-8"))
    for nombre in ("pqrs-bot", "httpx"):                       # sin el registro de cada mensaje
        logging.getLogger(nombre).setLevel(logging.WARNING)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Config(wa_token="simulado", phone_number_id="1", verify_token="simulado", app_secret=SECRETO,
                     admin_token="simulado", db_path=Path(tmp) / "conversaciones.db", modelo_path=a.modelo)
        wa = WhatsAppSimulado()
        with TestClient(crear_app(cfg, wa)) as cliente:
            bot = Bot(cliente, wa)
            modelo = cliente.app.state.modelo
            if getattr(modelo, "principal", modelo).ruta.resolve() != a.modelo.resolve():
                raise SystemExit(f"No se pudo cargar {a.modelo} y el bot cayó a {modelo.nombre}: no se mide nada.")
            dm = probar_mensajes(bot, modelo, casos["mensajes"])
            dc = probar_conversaciones(bot, casos["conversaciones"])

    texto, datos = resumir(dm, dc, modelo, a.modelo)
    carpeta = a.salida / f"{datetime.now():%Y%m%d-%H%M}_{datos['modelo']['sha256']}"
    carpeta.mkdir(parents=True, exist_ok=True)
    dm.to_csv(carpeta / "mensajes_detalle.csv", index=False)
    dc.to_csv(carpeta / "conversaciones_detalle.csv", index=False)
    (carpeta / "resumen.json").write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    (carpeta / "resumen.md").write_text(texto, encoding="utf-8")
    print(texto)
    print(f"Resultados guardados en {carpeta.relative_to(RAIZ) if carpeta.is_relative_to(RAIZ) else carpeta}")


if __name__ == "__main__":
    main()
