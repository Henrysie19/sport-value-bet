# Sport Value Bet

Proyecto educativo para explorar predicciones probabilísticas de fútbol 1X2: gana el local, empate o gana el visitante. El flujo obtiene resultados históricos y próximos partidos de fuentes públicas, los guarda en PostgreSQL y presenta predicciones y métricas en Streamlit.

El modelo no usa cuotas ni noticias para entrenar y no genera recomendaciones de apuesta. Las probabilidades son experimentales y no garantizan resultados. Las cuotas y noticias se consultan por acción explícita y se muestran como contexto independiente.

## Alcance y fuentes

| Competición/datos | Fuente y método | Cobertura implementada |
|---|---|---|
| Colombia Primera A, historial | Archivos Football.TXT de [OpenFootball](https://github.com/openfootball/south-america/tree/f51b2dcf5e0fab9f0abd5206ab8c24a413e67277/colombia), fijados a un commit | Temporadas 2023, 2024 y 2025; 2025 es parcial |
| English Premier League, Ligue 1, Serie A y La Liga, resultados y calendario | Archivos Football.TXT de [OpenFootball](https://github.com/openfootball) | Temporadas 2022/23–actual; el calendario de la temporada actual se actualiza al consultar fixtures |
| UEFA Champions League, historial | API pública de [OpenLigaDB](https://www.openligadb.de/) | Temporadas 2023–2026 |
| UEFA Europa League, historial | API pública de [OpenLigaDB](https://www.openligadb.de/) | Temporadas 2024 y 2026 |
| UEFA, próximos partidos | API de OpenLigaDB | Calendarios disponibles en la consulta |
| Colombia Primera A, Primera B, Copa Colombia y MLS, próximos partidos | API gratuita de [TheSportsDB](https://www.thesportsdb.com/free-sports-api) | La cobertura gratuita puede devolver solo el siguiente evento; no garantiza un calendario completo |
| Estadio y elevación | [TheSportsDB](https://www.thesportsdb.com/free-sports-api) para el estadio y [OpenTopoData](https://www.opentopodata.org/) con SRTM 90 m para elevación | Consulta bajo demanda por equipo; puede no haber una coincidencia exacta o coordenadas |
| Cuotas 1X2 actuales | [The Odds API](https://the-odds-api.com/liveapi/guides/v4/) | Se consulta una liga, mercado h2h y región por acción; la cobertura depende de las ligas y casas disponibles |
| Noticias por equipo/partido | [GNews](https://docs.gnews.io/endpoints/search-endpoint) | Búsqueda manual en español; devuelve hasta 10 resultados por consulta y puede no encontrar artículos relevantes |

OpenFootball entrega archivos descargables, no una API. Se consume el archivo directamente desde GitHub, sin extraer datos del HTML de una página. OpenLigaDB y TheSportsDB sí se consultan mediante endpoints HTTP. La cobertura de cada fuente puede cambiar. Primera B, Copa Colombia y MLS todavía no tienen historial suficiente integrado en el proyecto; sus fixtures pueden aparecer sin probabilidad. El modelo no extrapola resultados de otra competición ni inventa probabilidades.

Para resultados de OpenLigaDB se toma el marcador `After90Minutes`. Los partidos colombianos sin marcador y los definidos por penales o tiempo extra se excluyen del target 1X2. Los registros con marcadores contradictorios se reportan y no se importan. `ingest-history` descarga resultados desde 2022/23 para las cuatro ligas europeas adicionales y los guarda en PostgreSQL con claves de competición separadas.

## Cómo funciona

1. **Ingesta:** consulta las fuentes y guarda copias locales de las respuestas en `data/source_snapshots/`. El historial colombiano queda vinculado a un commit específico de OpenFootball; los calendarios/resultados de las cuatro ligas europeas se incorporan desde sus archivos de temporada.
2. **Validación y almacenamiento:** comprueba campos, fechas, goles e identificadores; rechaza duplicados y usa `UPSERT` para repetir la carga sin duplicar registros. PostgreSQL se ejecuta en Docker y conserva sus datos en un volumen.
3. **Features previas al partido:** mantiene un Elo secuencial, forma y goles recientes (últimos cinco partidos), días de descanso y cantidad de partidos previos. Los resultados del mismo día no se incorporan a las features de otros partidos de ese día.
4. **Modelo y backtest:** compara una regresión logística 1X2 con un baseline que predice las frecuencias de resultados del conjunto de entrenamiento. La evaluación respeta el orden temporal: temporadas anteriores para entrenar y la más reciente para probar. Si solo existe una temporada, usa un corte cronológico 80/20.
5. **Fixtures y dashboard:** consulta partidos futuros, guarda una única instantánea de cada pronóstico antes del inicio y muestra resultados en Streamlit. El modelo 1X2 se ajusta en memoria; las predicciones y su fecha de corte quedan guardadas para poder compararlas con marcadores reales sin fuga de información.
6. **Marcador exacto:** estima por separado el marcador modal con una distribución Poisson y el historial de goles previo. Se omite si el local no tiene cinco partidos previos en casa o el visitante cinco fuera; no es una salida del clasificador 1X2.

### Diagrama del flujo

```mermaid
flowchart TD
    A[Iniciar el pipeline o abrir Streamlit] --> B{Flujo solicitado}

    B -->|Cargar historial| C[OpenFootball y OpenLigaDB]
    C --> D[Descargar y guardar snapshots]
    D --> E[Parsear, normalizar y validar partidos]
    E --> F[PostgreSQL: UPSERT de resultados históricos]

    B -->|Actualizar fixtures| G[Consultar OpenLigaDB y TheSportsDB]
    G --> H[Validar y normalizar próximos partidos]
    H --> I[PostgreSQL: UPSERT de fixtures]

    F --> J[Historial disponible]
    I --> K[Fixtures disponibles]
    J --> L[Construir features previas al partido]
    K --> L
    L --> M{¿Al menos 50 partidos y las 3 clases 1X2?}
    M -->|No| N[No generar predicción para esa competición]
    M -->|Sí| O[Ajustar regresión logística 1X2 en memoria]
    O --> P[Calcular probabilidades local, empate y visitante]
    J --> Q[Estimar marcador modal Poisson por separado]
    K --> Q
    Q --> R{¿Hay 5 partidos previos como local y 5 como visitante?}
    R -->|Sí| S[Agregar marcador exacto estimado]
    R -->|No| T[Omitir marcador exacto]
    P --> U[Guardar pronóstico una sola vez antes del inicio]
    S --> U
    T --> U
    U --> V[Mostrar partidos, predicciones y métricas en Streamlit]
    V --> W[Después del partido: registrar marcador real]
    W --> X[Comparar resultado real con pronóstico guardado]

    B -->|Evaluar historial| Y[Backtest cronológico]
    J --> Y
    Y --> Z[Comparar regresión logística y baseline]
    Z --> V

    B -->|Consultar contexto opcional| AA[Cuotas, noticias o perfiles de estadio]
    AA --> AB[Guardar snapshots o perfiles y mostrarlos en dashboard]
    AB -. No modifican el entrenamiento ni las predicciones .-> V
```

Se exigen al menos 50 partidos de entrenamiento y las tres clases 1X2 para evaluar o predecir una competición. Es un umbral mínimo, no el tamaño máximo del entrenamiento. El dashboard advierte si el historial disponible tiene más de 365 días.
Si una competición no alcanza ese umbral, sus fixtures permanecen visibles pero sin probabilidades; el dashboard muestra cuáles requieren cargar o ampliar historial. Las predicciones se entrenan solo con partidos de la misma competición.

Los perfiles de estadio se consultan de forma explícita, en lotes de hasta 20 equipos. Solo se acepta una coincidencia exacta del nombre normalizado para evitar asignar sedes ambiguas. La elevación se conserva como contexto descriptivo y **no es una variable del modelo**: antes de probarla como feature habrá que medir su cobertura y compararla en un backtest temporal.

Las cuotas se conservan como snapshots y se vinculan a fixtures cuando coinciden los equipos normalizados (incluyendo alias de clubes entre proveedores) y el horario está dentro de tres horas si la fuente del fixture informa la hora, o dentro de 36 horas si solo informa la fecha. Al vincular un evento de The Odds API, su hora exacta actualiza el fixture y se convierte a la hora de Bogotá para mostrarla. Los eventos que no se pueden vincular siguen visibles con la probabilidad del modelo vacía. La probabilidad de mercado se normaliza para retirar el margen del bookmaker; la diferencia con el modelo es descriptiva, no una recomendación. Las cuotas históricas no forman parte del entrenamiento.

La bitácora de noticias guarda titular, medio, enlace, fecha de publicación y fechas de consulta. No descarga el artículo completo ni incorpora noticias a las predicciones. El plan gratuito de GNews permite hasta 100 solicitudes al día, 10 artículos por solicitud, contenido de hasta 250 caracteres y un retraso de hasta 12 horas; es para uso no comercial. Si se necesita información en tiempo real o un uso comercial, hay que revisar el plan vigente de [GNews](https://gnews.io/pricing). El proyecto no activa ni contrata planes pagos.

## Requisitos

- Python 3.10 o superior.
- [`uv`](https://docs.astral.sh/uv/) para sincronizar las dependencias.
- Docker con Docker Compose para PostgreSQL.
- DBeaver es opcional; sirve para inspeccionar la base de datos.

## Instalación desde un clon

Desde la carpeta del proyecto, instala las dependencias declaradas en `pyproject.toml` y fijadas en `uv.lock`:

```shell
uv sync
```

Si `.env` todavía no existe, crea una copia de la plantilla. No reemplaces un `.env` que ya contenga configuración local.

PowerShell:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

macOS/Linux:

```shell
test -f .env || cp .env.example .env
```

Configura en `.env` una contraseña local para PostgreSQL. El puerto predeterminado es `5433`; si ya está ocupado, cambia `SPORTS_POSTGRES_PORT` a un puerto libre y usa ese mismo archivo para Compose y para la aplicación. El historial, las predicciones y Streamlit funcionan sin claves de cuotas/noticias. Para habilitar esas consultas, agrega tus claves locales `THE_ODDS_API_KEY` y `GNEWS_API_KEY`; puedes obtenerlas en [The Odds API](https://the-odds-api.com/) y [GNews](https://gnews.io/register). No las compartas ni las subas al repositorio. Algunas variables de FBref que aparecen en la plantilla pertenecen a código heredado y no se usan en la ingesta nueva.

Inicia PostgreSQL:

```shell
docker compose up -d postgres
```

El esquema se crea automáticamente al ejecutar los comandos del pipeline o al abrir Streamlit por primera vez.

## Comandos

Descargar, validar e insertar el historial:

```shell
uv run python -m src.pipeline ingest-history
```

Consultar y actualizar los fixtures disponibles:

```shell
uv run python -m src.pipeline refresh-fixtures
```

Mostrar cobertura y métricas del backtest:

```shell
uv run python -m src.pipeline validate
```

Listar las ligas de fútbol disponibles en The Odds API (no consume créditos):

```shell
uv run python -m src.pipeline list-soccer-sports
```

Consultar una captura de cuotas h2h en una región:

```shell
uv run python -m src.pipeline refresh-odds --sport-key soccer_epl --region eu
```

Consultar y guardar noticias para un fixture existente:

```shell
uv run python -m src.pipeline refresh-news --source-id "ID_DEL_FIXTURE"
```

Consultar estadios y elevación de hasta 20 equipos por ejecución:

```shell
uv run python -m src.pipeline refresh-venues
```

Repite el comando si quedan equipos pendientes. Para reintentar nombres previamente marcados sin una coincidencia exacta:

```shell
uv run python -m src.pipeline refresh-venues --retry-unmatched
```

Iniciar la aplicación:

```shell
uv run streamlit run app.py
```

Ejecuta estos comandos desde la carpeta del proyecto y con el mismo `.env` de PostgreSQL. `ingest-history` y `refresh-fixtures` se pueden repetir: los datos se actualizan por identificador de origen.

## Uso de Streamlit

- **Próximos partidos:** al abrir una sesión nueva, consulta los calendarios completos de Premier League, Ligue 1, Serie A y La Liga en OpenFootball, UEFA en OpenLigaDB, y fixtures disponibles de Colombia/MLS en TheSportsDB; el botón **Actualizar fixtures ahora** repite esa consulta. Las horas confirmadas se muestran en hora de Colombia. Si el calendario solo informa la fecha, se muestra “hora por confirmar”; por seguridad, el fixture deja de ser simulable al comenzar ese día en la zona local de la competición. Una hora exacta recibida de The Odds API reemplaza el horario estimado. La cobertura de Colombia Primera B, Copa Colombia y MLS depende de TheSportsDB y puede limitarse a un siguiente partido.
- **Ligas adicionales:** selecciona Premier League, La Liga, Serie A, Ligue 1 o MLS antes de actualizar los fixtures. Las ligas colombianas y las competiciones UEFA ya se consultan siempre.
- **Filtros:** permite limitar las tablas por liga, rango de fechas, equipo local/visitante y partido.
- **Predicción 1X2 y marcador:** muestra el resultado con mayor probabilidad y las probabilidades de victoria local, empate y victoria visitante; también presenta el marcador exacto modal Poisson cuando hay historial suficiente. Un fixture sin predicción 1X2 no cumple el umbral de historial o pertenece a una competición sin historial.
- **Estadios y altitud:** el expander permite consultar un lote manualmente. La tabla muestra estadio y elevación del equipo local cuando existe una coincidencia; equipos sin correspondencia aparecen como «Sin dato». Consultar estos datos no cambia las probabilidades ni el resultado estimado.
- **Cuotas:** carga ligas disponibles y consulta manualmente una sola región con el mercado h2h. La API informa el consumo/restante de créditos; el plan gratuito publicado ofrece 500 créditos al mes y cada región/mercado solicitado consume créditos. La lectura rápida muestra todos los resultados 1X2: usa la mediana de las probabilidades sin margen de las casas disponibles, la mejor cuota observada y calcula `EV = (probabilidad del modelo × cuota) - 1`. Un EV positivo solo indica una diferencia matemática según este modelo experimental; no es una recomendación ni garantiza resultados. La tabla detallada conserva las cuotas y timestamps por casa. No se consulta automáticamente al abrir Streamlit.
- **Simulador de Apuestas:** los controles compartidos permiten seleccionar hasta 15 próximos partidos con predicción 1X2, elegir un resultado por partido y usar la mejor cuota observada o una cuota decimal manual. El saldo inicial del Bankroll Tracker es editable y parte de COP 200.000; el presupuesto sugerido por jornada equivale al 5% de la banca disponible, redondeado a COP 100 y con un mínimo de COP 5.000, pero se puede editar. La pestaña **Sencillas vs. Parlay** compara pagos, ganancias, EV y probabilidades; para sencillas enumera exactamente los escenarios posibles. La pestaña **Estrategia Escalera (Portafolio)** ordena las selecciones principales por probabilidad del modelo y distribuye el presupuesto entre Escudo, Motor y Cohete. El Escudo usa por defecto la selección principal de mayor probabilidad, pero puedes elegir otro partido y resultado 1X2 (por ejemplo, el equipo contrario). Motor incluye por defecto las dos selecciones principales y Cohete todas; puedes editar por separado qué selecciones principales ya configuradas lleva cada ticket. Los escenarios reconocen que los resultados 1X2 del mismo partido son excluyentes y suponen independencia entre partidos. La escalera limita el Escudo al 75% del presupuesto cuando su monto calculado alcanza ese umbral; el resto se distribuye entre los otros niveles, con el residuo del redondeo asignado al Cohete. Se puede indicar una casa y congelar la escalera como Paper Trading: PostgreSQL conserva el presupuesto, las cuotas y selecciones congeladas, y los resultados se liquidan al guardar marcadores reales o al usar **Recalcular / Liquidar pendientes**. **Historial Paper Trading** presenta los retornos y utilidades de cada portafolio, la supervivencia del Escudo y tres curvas de banca cronológicas: Escalera, Sencillas iguales y Parlay puro, calculadas sobre las mismas selecciones, cuotas y presupuesto. Los benchmarks alternativos se completan cuando todos los partidos de esa jornada tienen marcador. Las simulaciones son educativas: no son recomendaciones ni ejecutan apuestas.
- **Noticias:** elige un partido filtrado y consulta manualmente titulares que mencionen a cualquiera de los equipos. Se guarda la bitácora con fechas, medio, breve descripción y enlace a la fuente original. GNews Free puede retrasar hasta 12 horas la información; por eso la fecha de publicación y consulta se muestran por separado. La bitácora no cambia las predicciones.
- **Marcadores reales:** en partidos cuya hora de inicio ya pasó, introduce los goles de local y visitante y guarda los cambios. El resultado 1X2 real se deriva automáticamente y liquida los tickets de Paper Trading que ya tengan todas sus patas resueltas (o que hayan fallado). Verde claro indica acierto 1X2; verde más intenso indica que también coincidió el marcador exacto. Los pronósticos se guardan antes del inicio y no se reemplazan en consultas posteriores.
- **Historial antiguo:** una advertencia indica cuándo los resultados disponibles están a más de 365 días del partido.
- **Evaluación temporal:** presenta temporadas y cantidad de partidos usados, compara log loss entre el modelo y el baseline, dibuja la calibración y la matriz de confusión.

Log loss y Brier score más bajos son mejores; accuracy y macro-F1 más altos son mejores. La curva de calibración es un diagnóstico: no significa que el modelo ya haya sido calibrado. La evaluación se calcula desde la base de datos cuando se abre el dashboard; no se guarda como un modelo o reporte binario.

## Base de datos

Compose expone PostgreSQL en `127.0.0.1`, por el puerto indicado en `SPORTS_POSTGRES_PORT`, y usa el volumen `sport_value_bet_postgres_data`. Para DBeaver, usa host `127.0.0.1`, ese puerto y el nombre de base de datos, usuario y contraseña configurados localmente en `.env`.

El volumen conserva el historial al detener o recrear el contenedor. No uses `docker compose down -v` si quieres conservar esos datos.

## Pruebas

Las pruebas unitarias se ejecutan sin consultar las APIs:

```shell
uv run python -m unittest discover -s tests -v
```

Cubren parsing y validación de fuentes, exclusión de resultados por penales o con marcadores inconsistentes, fixtures, respuestas simuladas de las APIs de cuotas/noticias/estadios, vinculación estricta de cuotas con partidos, normalización de probabilidades y snapshots, procesamiento por lotes, features sin fuga del resultado del mismo día, backtesting cronológico, predicción de marcador exacto, simulaciones de parlay y sencillas con escenarios exactos, y validación de goles registrados manualmente. También se mantienen pruebas del prototipo anterior, que no forma parte del pipeline 1X2 actual.

El comando heredado `python -m src.main odds` consulta The Odds API y no es necesario para instalar, cargar datos, entrenar ni abrir este dashboard.
