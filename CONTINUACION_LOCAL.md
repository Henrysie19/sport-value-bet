# Continuacion local - Sport Value Bet

**Fecha de corte:** 12 de diciembre de 2026.

## Estado al salir

Se continuo desde el ajuste anterior de fixtures y Paper Trading.

Se amplio la consulta de partidos futuros a las nueve ligas solicitadas:

- Colombian Liga DIMAYOR
- Colombian Torneo DIMAYOR
- Copa Colombia
- English Premier League
- French Ligue 1
- Italian Serie A
- Major League Soccer
- Spanish La Liga
- UEFA Champions League
- UEFA Europa League

Nota: la lista final tiene diez opciones porque las ligas europeas adicionales suman dos a las ocho ligas domesticas/cupo.

## Cambios realizados

- Se amplio `src/sources.py` para filtrar fixtures por competicion.
- Se agrego el mapa de las ligas en `app.py`.
- El Streamlit permite seleccionar las ligas desde el panel de fixtures.
- Se agregaron filtros de `competition_keys` en `src/workflow.py`.
- Se agrego una ruta opcional de historial TheSportsDB para:
  - Colombian Liga DIMAYOR
  - Colombian Torneo DIMAYOR
  - Copa Colombia
  - Major League Soccer
- Se agrego el parser `parse_thesportsdb_history`.
- Se agrego una prueba unitaria para el parser TheSportsDB.
- Se actualizo la ingesta historica para incluir el historial TheSportsDB solo si una liga alcanza al menos 50 partidos.

## Datos verificados

- La consulta viva encontro **954 fixtures** y los guardo en PostgreSQL.
- Se encontraron partidos reales de diciembre de 2026 en:
  - Liga DIMAYOR
  - Copa Colombia
  - MLS
  - Premier League
  - Ligue 1
  - Serie A
  - La Liga
- Las ligas europeas tambien tienen fixtures disponibles.
- La ingesta completa guardo **8037 resultados historicos**.
- `uv run pytest -q` paso: **87 pruebas y 15 subpruebas**.
- `uv run python -m src.pipeline validate` confirmo cobertura y backtesting para:
  - Colombia Primera A
  - Premier League
  - Ligue 1
  - Serie A
  - La Liga
  - Champions League
  - Europa League

## Cobertura historica que falta

Todavia no aparecio cobertura suficiente en la validacion para:

- Colombian Torneo DIMAYOR
- Copa Colombia
- Major League Soccer

Esto no significa que no existan datos: significa que TheSportsDB no devolvio al menos 50 resultados finales validos y temporales al ejecutar la ingesta. Sus fixtures no deben entrenarse mientras no exista esa cobertura.

TheSportsDB devolvio respuestas limitadas o 1015 durante las pruebas en vivo. Al retomar debe ejecutarse la ingesta nuevamente cuando no haya limitacion.

## Resultado de la continuacion de esta sesion

- Se corrigio `_get_response` para reintentar respuestas HTTP 429 y errores transitorios.
- Se agrego una prueba unitaria para el reintento.
- Se reejecuto `uv run python -m src.pipeline ingest-history`.
- La reingesta completo sin errores y el conteo persistido sigue siendo 8037 resultados.
- PostgreSQL no contiene filas historicas elegibles para:
  - Colombian Torneo DIMAYOR
  - Copa Colombia
  - Major League Soccer
- Por tanto, esas ligas siguen visibles para fixtures pero no deben mostrar pronostico hasta incorporar una fuente historica validada.

## Vinculacion automatica de cuotas

- Se agrego `sync_odds_fixture_links()` para relacionar snapshots antiguos y nuevos con los fixtures actuales.
- El cruce ahora acepta equipos en orden inverso entre The Odds API y el fixture.
- El Streamlit sincroniza los enlaces al iniciar y al actualizar partidos.
- `refresh_fixtures()` tambien vuelve a intentar relacionar cuotas ya guardadas.
- La sincronizacion real contra PostgreSQL actualizo 1932 snapshots y encontro 2172 snapshots vinculables.
- La suite completa paso con 90 pruebas y 15 subpruebas.

## Correccion de horarios locales

- Se detecto una inconsistencia en TheSportsDB: para partidos colombianos `strTimestamp`
  no coincide con `strTimeLocal`.
- Ahora la ingesta usa `dateEventLocal` y `strTimeLocal` para Liga DIMAYOR,
  Torneo DIMAYOR y Copa Colombia, convirtiendolos a UTC internamente.
- La interfaz sigue mostrando todos los partidos en `America/Bogota`.
- Los partidos europeos siguen usando la zona local de la fuente antes de convertir
  a UTC; desde Streamlit se presentan en hora de Colombia.
- Ejemplo corregido: Independiente Santa Fe vs Atletico Bucaramanga uso
  `16:00 Colombia` / `21:00 UTC`, por lo que ya no debe aparecer como futuro
  una vez iniciado.
- Se agregaron pruebas para distinguir fixtures colombianos de fixtures MLS.

## Manejo de fecha sin hora en ligas europeas

- Se verifico Cagliari Calcio vs Venezia FC en el snapshot de OpenFootball:
  aparece `Sun Dec 13` sin hora exacta.
- Antes el parser inventaba 12:00 hora de Roma, y eso se veia como 06:00 en Bogota.
- Ahora esos fixtures se marcan internamente sin hora confirmada y en la UI aparecen
  como “Fecha de calendario: ... — hora por confirmar”.
- Si The Odds API tiene el evento, se puede vincular por equipos y fecha hasta 36
  horas cuando el fixture carece de hora, y la hora exacta del proveedor actualiza
  el fixture persistido.
- Sin hora confirmada, un fixture deja de ser simulable al comenzar la fecha local
  de la competicion. Esto es conservador: para Italia puede suceder en la tarde del
  dia anterior en Bogota.
- Se refrescaron fixtures: Cagliari–Venezia quedo con `local_kickoff = NULL`.
- No se encontro snapshot de Odds API para Cagliari–Venezia, asi que su hora real
  sigue sin confirmar. Para horarios exactos de otros fixtures, consultar cuotas.
- Suite actual: 97 pruebas y 15 subpruebas aprobadas.
- La sincronizacion posterior encontro hasta 2514 snapshots vinculables.

## Verificacion de la interfaz

- `AppTest` con la actualizacion de fixtures en vivo agoto el timeout de 60 segundos;
  no se confirmo si el retraso provenia de una fuente externa.
- Se ejecuto de nuevo `AppTest` con la actualizacion inicial de fixtures omitida:
  no hubo excepciones y la app completo el render. Streamlit emitio dos advertencias
  de `ScriptRunContext` propias de la ejecucion en modo de prueba.
- Para comprobar el flujo con proveedores reales, ejecutar Streamlit y actualizar
  fixtures desde la aplicacion; esa validacion interactiva sigue pendiente.

## Pendientes al reanudar

1. Ejecutar `uv run python -m src.pipeline ingest-history` sin limitacion 1015/429.
2. Confirmar si TheSportsDB devuelve 50 o mas resultados validos para Primera B, Copa Colombia y MLS.
3. Si no hay suficiente historia, incorporar otra fuente historica valida para esas ligas.
4. Ampliar `THESPORTSDB_HISTORY_LEAGUES` y las pruebas solo si se confirma la fuente.
5. Ejecutar:
   - `uv run pytest -q`
   - `uv run python -m src.pipeline validate`
   - `uv run python -m src.pipeline refresh-fixtures`
6. Abrir Streamlit y confirmar que los partidos de diciembre aparecen en las ligas seleccionadas.

## Comandos utiles

```shell
docker compose up -d postgres
uv run python -m src.pipeline ingest-history
uv run python -m src.pipeline refresh-fixtures
uv run python -m src.pipeline validate
uv run streamlit run app.py
uv run pytest -q
```
