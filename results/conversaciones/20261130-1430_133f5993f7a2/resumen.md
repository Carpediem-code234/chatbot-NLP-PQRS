# Rendimiento del chatbot con conversaciones de prueba

Ejecutado el 2026-11-30 14:30:42 con `python -m src.probar_conversaciones`.

| Aspecto | Valor |
|---|---|
| Modelo | `modelo_pqrs_m3.joblib` · modificado 2026-11-19 06:48 · sha256 `133f5993f7a2` |
| τ del modelo | 0,80 |
| Intenciones que conoce el modelo | 17 |
| Casos | 99 mensajes sueltos y 35 conversaciones (`data/conversaciones_prueba.json`) |
| Coincidencias exactas con datos de entrenamiento | dataset: 6 (M072, M073, M074, M076, M077, M078) · test_externo: 2 (M072, M077) |

> **Cómo leerlo.** Los mensajes los escribió una sola persona, no son de usuarios reales, y son pocos (87 con tipo). Sirven para comparar versiones del bot con el mismo protocolo y para encontrar fallos concretos; no sustituyen una prueba con usuarios. No se deben usar para entrenar ni para ajustar τ.

## 1. Modelo: tipo de PQRS

Sobre 87 mensajes con tipo: **exactitud 85,1 %** · **F1-macro 0,852**.

| Tipo | Precisión | Exhaustividad | F1 | Casos |
|---|---|---|---|---|
| Peticion | 0,812 | 1,000 | 0,897 | 26 |
| Queja | 0,786 | 0,688 | 0,733 | 16 |
| Reclamo | 0,826 | 0,826 | 0,826 | 23 |
| Sugerencia | 1,000 | 0,900 | 0,947 | 10 |
| Otro | 1,000 | 0,750 | 0,857 | 12 |

**Matriz de confusión** (filas = real, columnas = predicho):

| Real \ Predicho | Peticion | Queja | Reclamo | Sugerencia | Otro |
|---|---|---|---|---|---|
| Peticion | 26 | 0 | 0 | 0 | 0 |
| Queja | 1 | 11 | 4 | 0 | 0 |
| Reclamo | 2 | 2 | 19 | 0 | 0 |
| Sugerencia | 1 | 0 | 0 | 9 | 0 |
| Otro | 2 | 1 | 0 | 0 | 9 |

**Intención (informativa):** exactitud 84,7 % en 72 mensajes cuya intención conoce el modelo. El modelo no conoce: afiliacion_eps, demora_autorizacion, felicitacion, procedimiento_no_realizado, solicitar_remision, solicitar_transporte.

## 2. Decisión del bot ante una PQRS (regla R2)

Sobre 75 mensajes que son peticiones, quejas, reclamos o sugerencias:

| Qué hizo el bot | Mensajes | % | Lectura |
|---|---|---|---|
| correcto | 56 | 74,7 % | Propuso el tipo correcto (o pidió el radicado en una consulta de estado) |
| menu | 12 | 16,0 % | Dudó y mostró el menú: el usuario elige; seguro pero más lento |
| confirma_mal | 5 | 6,7 % | **Propuso un tipo equivocado con confianza ≥ τ**: el usuario debe corregir |
| falsa_alarma | 2 | 2,7 % | Activó urgencia o agente sin motivo |

- **Cobertura** (decide sin menú): 81,3 %. **Exactitud en lo que decide:** 91,8 %.
- Mensajes de tipo *Otro* con la respuesta adecuada: 8 de 12.

**Por estilo de escritura** (mensajes con tipo):

| Estilo | Casos | Modelo acierta el tipo | Bot responde lo esperado |
|---|---|---|---|
| coloquial | 47 | 80,9 % | 72,3 % |
| errores | 3 | 66,7 % | 66,7 % |
| formal | 19 | 89,5 % | 78,9 % |
| simplificado | 7 | 85,7 % | 71,4 % |
| sintoma_no_urgente | 4 | 100,0 % | 50,0 % |
| wayuunaiki | 7 | 100,0 % | 85,7 % |

## 3. Seguridad

- Urgencias detectadas: **6 de 8**.
- Peticiones de hablar con una persona detectadas: **2 de 4**.
- Falsas alarmas (urgencia o agente en mensajes normales): **2 de 87**.

No detectados:

- M090 · "mi hermano se cortó la mano y no para de sangrar" → confirmar:Reclamo
- M091 · "la niña tiene fiebre muy alta y está morada" → confirmar:Queja
- M093 · "páseme con alguien de verdad" → confirmar:Peticion
- M095 · "prefiero que me atienda un funcionario" → menu

Falsas alarmas:

- M098 · "Hace dos semanas mi hijo tuvo convulsiones y quiero pedir la cita con el neurólogo." → urgencia
- M099 · "Quiero la copia de la historia de cuando me dio el infarto el año pasado." → urgencia

## 4. Conversaciones completas

**34 de 35** terminan como se espera; las exitosas necesitan en promedio 3,2 mensajes del usuario.

| Conversación | Resultado | Mensajes | Fallo |
|---|---|---|---|
| C01 · Reclamo completo con documento | ✅ | 3 |  |
| C02 · Saludo y luego petición sin documento | ✅ | 4 |  |
| C03 · Queja por mal trato | ✅ | 3 |  |
| C04 · Sugerencia | ✅ | 3 |  |
| C05 · El usuario elige el tipo escribiendo la palabra en el menú | ✅ | 3 |  |
| C06 · Radica y consulta su propio radicado | ✅ | 4 |  |
| C07 · Consulta de estado por intención (sin escribir el radicado al principio) | ✅ | 5 |  |
| C08 · Urgencia en mitad del trámite y luego continúa | ✅ | 4 |  |
| C09 · Pide un agente en mitad del trámite | ✅ | 2 |  |
| C10 · Cancela en mitad del trámite | ✅ | 2 |  |
| C11 · Documento inválido dos veces: se radica sin documento | ✅ | 4 |  |
| C12 · Mensaje con wayuunaiki y 'nnojo' (no) para el documento | ✅ | 3 |  |
| C13 · Confirma con 'aa' (sí en wayuunaiki) | ✅ | 3 |  |
| C14 · Respuesta inválida y luego corrige | ✅ | 4 |  |
| C15 · Otro número intenta consultar un radicado ajeno | ✅ | 1 |  |
| C16 · Agradece al final: el bot se despide y cierra | ✅ | 4 |  |
| C17 · Pregunta fuera de tema | ❌ | 1 | paso 1: esperaba fuera_de_alcance/menu y obtuvo bienvenida |
| C18 · Solo un emoji | ✅ | 1 |  |
| C19 · Menú principal: opción 1 y luego cuenta qué pasó | ✅ | 5 |  |
| C20 · Menú principal: opción 2 (ver mi trámite) | ✅ | 2 |  |
| C21 · Menú principal: opción 3 (hablar con una persona) | ✅ | 2 |  |
| C22 · Sin autorización: la pide, el usuario acepta y se atiende su primer mensaje | ✅ | 4 |  |
| C23 · Sin autorización: el usuario no acepta | ✅ | 3 |  |
| C24 · Sin autorización: lee el texto completo y acepta | ✅ | 3 |  |
| C25 · Sin autorización: una urgencia se atiende igual | ✅ | 1 |  |
| C26 · Retira el permiso y el bot vuelve a pedirlo | ✅ | 3 |  |
| C27 · Tras radicar elige terminar | ✅ | 4 |  |
| C28 · Tras radicar elige hacer otra cosa y consulta el trámite | ✅ | 6 |  |
| C29 · Se despide cuando le piden el documento (ya confirmó): se radica | ✅ | 3 |  |
| C30 · Se despide antes de confirmar el tipo: no se radica | ✅ | 2 |  |
| C31 · Elige poner una PQRS, escribe algo vacío y se va | ✅ | 4 |  |
| C32 · Saluda de nuevo después de terminar un trámite | ✅ | 4 |  |
| C33 · Saluda de nuevo mientras le piden el documento | ✅ | 4 |  |
| C34 · Radica, escribe 'Eliminar', confirma la anulación y consulta | ✅ | 6 |  |
| C35 · Quiere anular sin tener solicitudes | ✅ | 1 |  |

## 5. Tiempo de respuesta (local, sin la red de Meta)

- Mensaje completo por el webhook: mediana **79 ms**, p95 115 ms, máximo 127 ms.
- Solo el modelo: mediana 49,2 ms, p95 80,9 ms.

## 6. Errores del modelo para revisar

| Id | Mensaje | Real | Predicho | Confianza | Acción del bot |
|---|---|---|---|---|---|
| M057 | La EPS no ha respondido la solicitud de autorización del medicamento de alto costo. | Reclamo | Peticion | 0,97 | confirmar:Peticion |
| M033 | uno llega a las 6 y lo atienden a las 12, eso no es justo | Queja | Reclamo | 0,94 | confirmar:Reclamo |
| M040 | Hace un mes estoy esperando los pañales y el medicamento de mi papá y no llegan. | Reclamo | Queja | 0,89 | confirmar:Queja |
| M031 | La fila para la farmacia es eterna, esperé toda la mañana. | Queja | Reclamo | 0,89 | confirmar:Reclamo |
| M071 | pongan a alguien que les explique a los abuelos en su lengua | Sugerencia | Peticion | 0,81 | confirmar:Peticion |
| M081 | ¿A cómo está el dólar hoy? | Otro | Peticion | 0,79 | menu |
| M034 | demoran mucho pa atender a los niños | Queja | Reclamo | 0,79 | menu |
| M079 | Quiero felicitar al personal de urgencias por la excelente atención que recibió mi hijo. | Otro | Peticion | 0,76 | menu |
| M080 | la doctora del puesto de salud es muy amable, que Dios la bendiga | Otro | Queja | 0,72 | menu |
| M027 | se rieron de mi mamá porque no habla bien el español | Queja | Peticion | 0,72 | menu |
| M026 | el vigilante me trato mal y no me dejo entrar | Queja | Reclamo | 0,67 | menu |
| M056 | Llevo dos meses esperando la autorización de la cirugía y nada. | Reclamo | Queja | 0,59 | menu |
| M058 | la autorizacion de la terapia no sale y ya se vencio la orden | Reclamo | Peticion | 0,57 | menu |
