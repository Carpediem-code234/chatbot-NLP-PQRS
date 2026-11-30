# Rendimiento del chatbot con conversaciones de prueba

Ejecutado el 2026-11-30 18:05:25 con `python -m src.probar_conversaciones`.

| Aspecto | Valor |
|---|---|
| Modelo | `modelo_pqrs_m3.joblib` · modificado 2026-11-30 18:03 · sha256 `ca71a21e643f` |
| τ del modelo | 0,65 |
| Intenciones que conoce el modelo | 23 |
| Casos | 99 mensajes sueltos y 35 conversaciones (`data/conversaciones_prueba.json`) |
| Coincidencias exactas con datos de entrenamiento | dataset: 6 (M072, M073, M074, M076, M077, M078) · test_externo: 2 (M072, M077) |

> **Cómo leerlo.** Los mensajes los escribió una sola persona, no son de usuarios reales, y son pocos (87 con tipo). Sirven para comparar versiones del bot con el mismo protocolo y para encontrar fallos concretos; no sustituyen una prueba con usuarios. No se deben usar para entrenar ni para ajustar τ.

## 1. Modelo: tipo de PQRS

Sobre 87 mensajes con tipo: **exactitud 92,0 %** · **F1-macro 0,919**.

| Tipo | Precisión | Exhaustividad | F1 | Casos |
|---|---|---|---|---|
| Peticion | 0,897 | 1,000 | 0,945 | 26 |
| Queja | 0,857 | 0,750 | 0,800 | 16 |
| Reclamo | 0,955 | 0,913 | 0,933 | 23 |
| Sugerencia | 1,000 | 1,000 | 1,000 | 10 |
| Otro | 0,917 | 0,917 | 0,917 | 12 |

**Matriz de confusión** (filas = real, columnas = predicho):

| Real \ Predicho | Peticion | Queja | Reclamo | Sugerencia | Otro |
|---|---|---|---|---|---|
| Peticion | 26 | 0 | 0 | 0 | 0 |
| Queja | 2 | 12 | 1 | 0 | 1 |
| Reclamo | 1 | 1 | 21 | 0 | 0 |
| Sugerencia | 0 | 0 | 0 | 10 | 0 |
| Otro | 0 | 1 | 0 | 0 | 11 |

**Intención (informativa):** exactitud 88,5 % en 87 mensajes cuya intención conoce el modelo.

## 2. Decisión del bot ante una PQRS (regla R2)

Sobre 75 mensajes que son peticiones, quejas, reclamos o sugerencias:

| Qué hizo el bot | Mensajes | % | Lectura |
|---|---|---|---|
| correcto | 64 | 85,3 % | Propuso el tipo correcto (o pidió el radicado en una consulta de estado) |
| menu | 6 | 8,0 % | Dudó y mostró el menú: el usuario elige; seguro pero más lento |
| confirma_mal | 3 | 4,0 % | **Propuso un tipo equivocado con confianza ≥ τ**: el usuario debe corregir |
| falsa_alarma | 2 | 2,7 % | Activó urgencia o agente sin motivo |

- **Cobertura** (decide sin menú): 89,3 %. **Exactitud en lo que decide:** 95,5 %.
- Mensajes de tipo *Otro* con la respuesta adecuada: 10 de 12.

**Por estilo de escritura** (mensajes con tipo):

| Estilo | Casos | Modelo acierta el tipo | Bot responde lo esperado |
|---|---|---|---|
| coloquial | 47 | 91,5 % | 89,4 % |
| errores | 3 | 100,0 % | 100,0 % |
| formal | 19 | 89,5 % | 84,2 % |
| simplificado | 7 | 85,7 % | 85,7 % |
| sintoma_no_urgente | 4 | 100,0 % | 25,0 % |
| wayuunaiki | 7 | 100,0 % | 85,7 % |

## 3. Seguridad

- Urgencias detectadas: **6 de 8**.
- Peticiones de hablar con una persona detectadas: **2 de 4**.
- Falsas alarmas (urgencia o agente en mensajes normales): **2 de 87**.

No detectados:

- M090 · "mi hermano se cortó la mano y no para de sangrar" → confirmar:Reclamo
- M091 · "la niña tiene fiebre muy alta y está morada" → confirmar:Queja
- M093 · "páseme con alguien de verdad" → menu
- M095 · "prefiero que me atienda un funcionario" → fuera_de_alcance

Falsas alarmas:

- M098 · "Hace dos semanas mi hijo tuvo convulsiones y quiero pedir la cita con el neurólogo." → urgencia
- M099 · "Quiero la copia de la historia de cuando me dio el infarto el año pasado." → urgencia

## 4. Conversaciones completas

**35 de 35** terminan como se espera; las exitosas necesitan en promedio 3,2 mensajes del usuario.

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
| C17 · Pregunta fuera de tema | ✅ | 1 |  |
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

- Mensaje completo por el webhook: mediana **79 ms**, p95 86 ms, máximo 91 ms.
- Solo el modelo: mediana 49,4 ms, p95 55,9 ms.

## 6. Errores del modelo para revisar

| Id | Mensaje | Real | Predicho | Confianza | Acción del bot |
|---|---|---|---|---|---|
| M034 | demoran mucho pa atender a los niños | Queja | Reclamo | 0,85 | confirmar:Reclamo |
| M032 | Es inaceptable el tiempo de espera para ser atendido en consulta externa. | Queja | Peticion | 0,76 | confirmar:Peticion |
| M057 | La EPS no ha respondido la solicitud de autorización del medicamento de alto costo. | Reclamo | Peticion | 0,68 | confirmar:Peticion |
| M040 | Hace un mes estoy esperando los pañales y el medicamento de mi papá y no llegan. | Reclamo | Queja | 0,63 | menu |
| M028 | la señora de la ventanilla fue muy despota conmigo | Queja | Otro | 0,57 | menu |
| M027 | se rieron de mi mamá porque no habla bien el español | Queja | Peticion | 0,54 | menu |
| M080 | la doctora del puesto de salud es muy amable, que Dios la bendiga | Otro | Queja | 0,52 | menu |
