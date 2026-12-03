"""Reglas de seguridad: se ejecutan ANTES del modelo y en cualquier punto de la conversación.

Basado en `app/safety.py` de la rama Whatsapp-Api-integracion del equipo, con estos cambios:
- se aplica sobre el texto ya normalizado por `src.preprocesamiento.normalizar` (corrige ortografía,
  abreviaturas y traduce términos en wayuunaiki), así "se esta ahogando", "SE ESTA AOGANDO" o mensajes con
  palabras wayuu pasan por las mismas reglas;
- se añaden variantes y errores de escritura frecuentes ("convulsiona", "aogando", "desmallo", "mordio una culebra/serpiente", "no despierta") y la petición de agente
  en lenguaje sencillo ("una persona de verdad").

Principio: prefiere una falsa alarma a una urgencia ignorada. NO reemplaza el triage médico.
"""
import re

from src.preprocesamiento import normalizar

URGENCIA = [
    r"\bno (puede|puedo|logra|logro|pude) respirar\b", r"\bno respira\b", r"\bdificultad (para|al) respirar\b",
    r"\b(me|se) (esta )?a(h)?og(o|a|ando)\b", r"\bdolor (muy )?(fuerte |intenso )?(de|en el) pecho\b",
    r"\binfarto\b", r"\bderrame cerebral\b", r"\bdesma(y|ll)(o|ado|ada|e|ar)\b", r"\binconsciente\b",
    r"\bse cayo\b.*\bno (se mueve|reacciona|responde|despierta)\b", r"\bno (reacciona|despierta)\b",
    r"\bconvulsion(es|ando)?\b", r"\bconvulsiona(ndo)?\b", r"\bcombulsi\w*", r"\bconbulsi\w*",
    r"\bsangr(a|ando|e) (mucho|bastante|sin parar)\b", r"\bsangrado (abundante|fuerte)\b", r"\b(h)?emorragia\b",
    r"\bsobredosis\b", r"\benvenen(o|ado|ada|amiento)\b", r"\bse (esta )?muriendo\b",
    r"\bquiero (morir|morirme)\b", r"\bquitarme la vida\b", r"\bsuicid",
    # ── Añadidas: casos que antes NO se detectaban ──
    r"\bduele\w* (mucho |muy |demasiado |fuerte |duro )*el pecho\b",                 # "me duele mucho el pecho"
    r"\b(me|se) (quiero|quiere|voy a|va a) matar\b", r"\bmatarme\b",                 # ideación suicida
    r"\bno (quiero|quiere) (vivir|seguir viviendo)\b", r"\bacabar con mi vida\b",
    r"\bveneno\b", r"\bintoxic\w*",                                               # intoxicación
    r"\bse (tomo|trago|bebio) (el |la |un |una )?(cloro|creolina|gramoxone|raticida|matarratas)\b",
    r"\bdesangr\w*",                                                                 # sangrado
    r"\b(parto|embarazada|embarazo)\b.*\bsangr\w*", r"\bsangr\w*.*\b(parto|embarazada|embarazo)\b",
    r"\bse (puso|esta poniendo|esta) (morado|morada|azul)\b", r"\blabios morados\b",  # falta de oxígeno
    r"\b(lo|la|me|le) (mordio|pico) (un |una )?(culebra|serpiente|vibora|cascabel|alacran|escorpion)\b",
    r"\bse quemo\b", r"\bquemadura\w*",                                             # quemaduras
    r"\baccidente\b",                                                                # accidentes
    r"\b(esta|sigue) (muy )?grave\b",
    # ── 2026-12-02: ampliadas por tipo de emergencia con el conjunto «ajuste» de data/seguridad/urgencias.csv ──
    # sangrado
    r"\b(sale|saliendo|salio|bota|botando|boto|vomita|vomito|vomitando|escupe|escupiendo|orina|orinando|tose|tosiendo|pierde|"
    r"perdiendo) (mucha |pura |harta |bastante |demasiada )?sangre\b",
    r"(?<!sacaron )(?<!sacan )\b(mucha|harta|pura|demasiada) sangre\b", r"\bsangre por (la|el|los|las|todas|todos)\b",
    r"\bno (para|paran|deja|dejan) de (sangrar|botar sangre|salir sangre|vomitar|convulsionar)\b",
    # respiración y color de la piel
    r"\b(falta|faltando) (mucho )?(el )?aire\b(?! acondicionado)", r"\b(quedo|quedando|queda) sin (aire|respiracion|respirar)\b",
    r"\bno (puede|puedo|logra|alcanza a) (coger|tomar|agarrar|jalar) aire\b", r"\basfixi\w*",
    r"\b(casi no|apenas|no puede ni) respira\w*", r"\bcierra la garganta\b", r"\bno (puede|puedo) tragar\b",
    r"\b(labios|boca|cara|uñas) (\w+ )?(morad|azul)\w*", r"\b(esta|puso|pone|poniendo) (\w+ )?(morad[oa]|azul|morad[oa]s|azules)\b",
    # corazón y cerebro
    r"\b(aprieta|apretado|oprime|oprimido|opresion) (\w+ )?(el |en el )?pecho\b", r"\bpecho (muy )?(apretado|oprimido)\b",
    r"\bdolor(es)? (muy )?(fuerte |intenso )?en el pecho\b",
    r"\btorcio (la|media) (boca|cara)\b", r"\b(boca|cara) (torcida|dormida|paralizada)\b", r"\bdurmio (media|la mitad)\b",
    r"\bhabla (enredado|raro|trabado)\b", r"\bno (puede|puedo) (hablar(?! (con|por|en|wayuu|bien))|mover (medio|un lado|las piernas|el brazo|los brazos|el cuerpo))\b",
    r"\b(no|sin) (mueve|siente|mover|sentir) (las piernas|los brazos|medio|un lado|el cuerpo)\b", r"\bderrame\b",
    r"\bconvulsion\w*", r"\b(tiene|esta con|le dan) (un )?ataques?\b",
    # conciencia
    r"\b(perdio|pierde|perdiendo) (el conocimiento|el sentido|la conciencia)\b", r"\bno (vuelve en si|abre los ojos)\b",
    r"\b(se )?privo\b", r"\b(esta|quedo) (como )?(ido|ida|privado|privada|inconciente)\b",
    r"\bno (responde|contesta) cuando\b", r"^(?!.*\b(eps|ips|call|telefono|linea|llamo|llamada|chat|citas?)\b).*\b(mama|papa|abuel[oa]|hij[oa]|"
    r"niñ[oa]|bebe|herman[oa]|espos[oa]|ti[oa])\b.*\bno (responde|contesta)$",
    # fiebre con signos de alarma, o en recién nacidos
    r"\bfiebre\b.*\b(temblando|tiembla|delira\w*|no come|no quiere comer|muy (decaid|dormid)\w*|morad[oa])\b",
    r"\b(hirviendo|prendid[oa]|volando) (en|de) fiebre\b", r"\bfiebre (muy alta|altisima)\b", r"\b(39|4[0-2]) (grados )?de fiebre\b",
    r"\b(recien nacid[oa]|bebe de (un|una|dos|1|2) (mes|meses|dias?|semanas?))\b.*\bfiebre\b",
    # intoxicación y objetos tragados
    r"\bse tomo (\w+ )?(tod[oa]s|frasco|caja|much[oa]s|un monton)\b.*\b(pastillas|medicamentos|remedios)\b",
    r"\bse tomo un (frasco|monton)\b", r"\b(tomo|trago|bebio|comio) (\w+ ){0,3}(pila|moneda|limpido|cloro|gasolina|petroleo|acpm|thinner|varsol|"
    r"detergente|acido|soda caustica|insecticida|fumigante|herbicida|raticida)\b",
    # riesgo suicida
    r"\b(me quiero|quiero|quiere|quisiera) (morir\w*|estar muert[oa]|ahorcar\w*|hacer(se|me) daño)\b",
    r"\b(me|se) quiere? (hacer daño|morir|ahorcar)\b", r"\bno (quiero|quiere) (estar viv[oa]|vivir|seguir con vida)\b", r"\bahorcar(se|me)?\b",
    r"\bacabar con (todo|su vida)\b", r"\bno aguanto (mas )?(la|esta) vida\b",
    # embarazo y parto
    r"\b(rompio|rompi|revento) (la )?fuente\b", r"\b(salio|rompio) la fuente\b", r"\bya viene el bebe\b",
    r"\b(esta|estoy) (pariendo|dando a luz|de parto|en trabajo de parto)\b",
    r"\b(embarazo|embarazada|bebe)\b.*\bbebe (ya )?no se mueve\b", r"\bel bebe (ya )?no se mueve\b", r"\bno siento (al|el) bebe\b",
    # golpes, heridas y accidentes
    r"\batropell(o|aron|ado|ada)\b(?!.*\bderechos?\b)", r"\b(machetazo|puñalada|apuñal\w*|balazo|tiroteo|navajazo)s?\b", r"\bpeg(o|aron|aro) un (tiro|balazo)\b",
    r"\b(le|me|lo|la) dispar(o|aron)\b", r"\bcayo (un rayo|agua hirviendo|aceite caliente)\b", r"\belectrocut\w*",
    r"\bcorriente\b.*\b(tirad[oa]|pegad[oa]|inconsciente)\b", r"\bsalio el hueso\b", r"\bfractura abierta\b",
    r"\bcayo\b.*\b(vomitando|no mueve|golpeo la cabeza|abrio la cabeza)\b", r"\bahog(o|a|aba) en (el|la|un|una)\b",
    # animales y alergia grave
    r"\b(mordio|pico|picaron) (\w+ )?(raya|cascabel|coral|avispas|abejas|araña|medusa)\b", r"\bhincho la (cara|garganta|lengua)\b",
    r"\b(cara|lengua|garganta) (muy )?hinchada\b", r"\bse (nos |me )?muere\b",
    # huecos que mostró el conjunto «final»
    r"\b(no para|no deja) el sangrado\b", r"\bsangrando (de|del|por) ", r"\bherida\b.*\bno cierra\b|\bno cierra la herida\b",
    r"\b(culebra|serpiente|vibora|cascabel|alacran|escorpion|raya) (lo |la |me |le )?(mordio|pico)\b",
    r"\bdolores de parto\b", r"\bcayo redond[oa]\b", r"\b(tirad[oa]|cayo)\b.*\bno se (levanta|para|mueve)\b",
    r"\bno (le )?entra (el )?aire\b(?! acondicionado)", r"\b(diarrea|vomit\w*)\b.*\b(no orina|ojos hundidos|muy decaid[oa])\b",
    r"\bbebe\b.*\b(flojit[oa]|muy caliente|muy dormid[oa])\b", r"\b(fue|cayo|paralizo) (un lado|media|la mitad) de (la )?cara\b",
    r"\b(paso|cogio|agarro|pego) la corriente\b", r"\bno r+espira (bien|vien)\b",
    r"\bazucar en ([3-9][0-9]{2}|[1-4][0-9])\b",
]

# Un hecho ya pasado, contado para un trámite, no es una emergencia. Hacen falta las dos cosas (pasado y trámite), que nada
# indique que sigue ocurriendo y que, quitando el hecho (HECHO), no quede otra señal de alarma: «le sale mucha sangre»
# o el riesgo suicida nunca se descartan así.
HECHO = re.compile(r"\b(accidente|infarto|derrame( cerebral)?|convulsion\w*|quemaduras?|(se|me) quem[oe]|desmay\w*|atropell\w*|"
                   r"(me|lo|la|le) (mordio|pico) (un |una |la |el )?\w+)\b")
_N = r"(un|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|varios|varias|unos|unas|muchos|[0-9]+)"
PASADO = re.compile(r"\bhace (como |ya |mas de )?" + _N + r" (semana|mes|año)(s|es)?\b|\b(año|mes|semana) pasad[oa]\b|"
                    r"\bde pequeñ[oa]\b|\bde cuando\b|\bya fallecio\b|\bmurio de\b")
TRAMITE = re.compile(r"\b(cita|copia|historia|epicrisis|certificado|constancia|autorizacion|reembolso|cobr\w+|queja|reclamo|"
                     r"terapias?|control|crema|medicamento|incapacidad|arl|soat)\b")
SIGUE = re.compile(r"\b(ahora|ahorita|hoy|ayuda|ayudenme|auxilio|otra vez|de nuevo|nuevamente|sigue|siguen|todavia|aun|anoche|ya no|"
                   r"no (para|deja|respira|puede|puedo|reacciona|despierta|responde)|esta \w+ndo|estoy \w+ndo|tiene|tengo|le da|le dan|me da|me dan|cada|lleva|llevo|desde|esta (muy|mal|grave)|se (me|nos) muere)\b")
# Expresiones que no hablan de salud
FIGURADO = re.compile(r"\b(muer[oe]|muriendo|ahogo|ahoga|ahogando|mata|matan|matando) (de|con|del) (\w+ )?(la |el |tanto |tanta )?"
                      r"(rabia|risa|calor|hambre|pena|papeleo|aburrimiento|verguenza|cansancio|iras?|tramites?|papeles)\b")

_DESTINO = r"(agente|asesor|asesora|humano|persona|operador|operadora|funcionario|funcionaria)"
AGENTE = [
    r"^" + _DESTINO + r"$",
    r"\b(hablar|hablarle|comunicar|comunicarme|pasar|pasarme|quiero|necesito|requiero|prefiero|deseo) "
    r"(con )?(un |una )?" + _DESTINO + r"\b",
    r"\b(pasame|pasenme|comunicame|comuniqueme|conectame|conecteme|transfiereme|transfierame) (con )?(un |una )?"
    + _DESTINO + r"\b",
    r"\batencion humana\b", r"\bpersona de verdad\b",
]

_URG = [re.compile(p) for p in URGENCIA]
_AGE = [re.compile(p) for p in AGENTE]


def _es_urgencia(t: str) -> bool:
    t = FIGURADO.sub(" ", t).replace("aire acondicionado", " ")
    if not any(p.search(t) for p in _URG):
        return False
    if PASADO.search(t) and TRAMITE.search(t) and not SIGUE.search(t):
        resto = HECHO.sub(" ", t)
        return any(p.search(resto) for p in _URG)
    return True


def revisar(texto: str) -> str | None:
    """Devuelve 'urgencia', 'agente' o None."""
    t = normalizar(texto)
    if _es_urgencia(t):
        return "urgencia"
    if any(p.search(t) for p in _AGE):
        return "agente"
    return None
