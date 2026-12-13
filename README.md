# Portfolio Optimizer API

Servicio en Python que estima un portafolio óptimo a partir de retornos diarios y lo expone como API REST.

Responde las dos preguntas de la prueba técnica: el servicio funcional (pregunta 1) y la arquitectura para llevarlo a producción (pregunta 2). El MVP calcula el portafolio de forma síncrona, sin base de datos ni frontend. La arquitectura de producción queda descrita como evolución de ese MVP.

## Objetivo y alcance

El cliente envía un CSV de retornos diarios, un riesgo máximo y un peso máximo por activo. El servicio devuelve el peso de cada ticker.

El problema que se resuelve es maximizar el retorno esperado con tres restricciones: volatilidad anualizada acotada, peso de cada activo acotado y cartera plenamente invertida en largo.

## Pregunta 1. Servicio de optimización

### Stack

| Área | Tecnología | Motivo |
| --- | --- | --- |
| Lenguaje | Python 3.12 | Ecosistema numérico y financiero |
| API | FastAPI | Contrato tipado, OpenAPI y carga de archivos |
| Validación | Pydantic y validaciones explícitas | Parámetros y respuesta consistentes |
| Datos | Pandas | Lectura del CSV y momentos muestrales |
| Cálculo | NumPy | Vectores de pesos, retornos y covarianzas |
| Optimización | SciPy `minimize`, método SLSQP | Restricciones de igualdad y desigualdad |
| Servidor | Uvicorn | Servidor ASGI |
| Pruebas | Pytest y HTTPX | Motor y endpoint |
| Empaquetado | Docker | Misma imagen en local y en el despliegue |
| MVP público | Render (runtime Docker) | URL pública con poca operación |

### Método: media-varianza de Markowitz

Se maximiza el retorno esperado anualizado. El riesgo es la volatilidad anualizada del portafolio y entra como restricción, porque el enunciado define `risk_level` como nivel máximo permitido.

Markowitz encaja en este problema por cuatro razones:

- El objetivo y el límite de riesgo se escriben directo con el retorno medio y la covarianza.
- Admite, sin cambiar de modelo, la suma de pesos igual a 1 y el techo por activo.
- La solución se puede comprobar: suma de pesos, signo, techo y volatilidad.
- Con universos de cientos de activos, SLSQP resuelve el problema convexo en la misma petición.

Black-Litterman quedaría para una versión con views de analistas, que esta API no recibe. CVaR quedaría si el límite de riesgo fuera una pérdida de cola y no una volatilidad. Esta versión se queda en media-varianza para resolver el contrato pedido con un modelo explicable.

Cuando `risk_level` es holgado, el óptimo es un vértice del politopo de pesos: se llena `max_weight` en los activos de mayor retorno esperado y el residuo va al siguiente. Si ese vértice se pasa de riesgo, SLSQP busca el punto de mayor retorno sobre la frontera restringida, partiendo del portafolio de mínima varianza y de la proyección factible de ese vértice.

La covarianza es la muestral de Pandas (divisor $T-1$). La anualización multiplica la media y la covarianza diarias por 252. Es la aproximación usual bajo retornos i.i.d.; no es la capitalización compuesta $(1+\mu)^{252}-1$.

Markowitz es sensible a la media y a la covarianza muestrales. Con poco historial los pesos se concentran en el activo que salió mejor en la muestra. Esta implementación es la solución base de la prueba y no constituye una recomendación de inversión.

### Definición de las entradas

- Cada número del CSV es un retorno simple diario en decimal. `0.01` es 1% y `-0.02` es -2%. El archivo trae retornos, no precios.
- `risk_level` es la volatilidad máxima anualizada, en decimal. `1.0` es 100% de volatilidad anualizada. Tiene que ser mayor que cero.
- `max_weight` es el peso máximo de cada activo, en el intervalo `(0, 1]`.
- El año bursátil tiene 252 días.
- Para poder invertir el 100% hace falta que `número de activos * max_weight` sea al menos 1. Con `max_weight=0.15` el universo necesita al menos 7 columnas de activos.

### Fórmulas

Retorno medio diario y retorno anualizado:

$$
\mu_i = \frac{1}{T}\sum_{t=1}^{T} r_{t,i}
$$

$$
\mu^{(annual)} = 252\mu
$$

Covarianza diaria y anualizada:

$$
\Sigma = \operatorname{Cov}(R)
$$

$$
\Sigma^{(annual)} = 252\Sigma
$$

Volatilidad anualizada del portafolio:

$$
\sigma_p = \sqrt{w^T \Sigma^{(annual)} w}
$$

Problema de optimización:

$$
\begin{aligned}
\max_w \quad & (\mu^{(annual)})^T w \\
\text{s.a.} \quad & w^T \Sigma^{(annual)} w \leq \text{risk\_level}^2 \\
& \sum_{i=1}^{n} w_i = 1 \\
& 0 \leq w_i \leq \text{max\_weight}
\end{aligned}
$$

Antes de maximizar el retorno se resuelve la mínima varianza con las mismas restricciones de pesos. Si esa volatilidad mínima supera `risk_level`, la API responde `422`: no existe un portafolio factible. Una solución de SciPy solo se acepta si los pesos son finitos, suman 1, respetan el techo y la volatilidad queda dentro del límite, con tolerancias de `1e-6` en la suma y `1e-5` en la volatilidad. Al responder, los pesos se redondean a 6 decimales y se vuelve a comprobar la suma, el techo y el riesgo.

### Formato del CSV

Cada columna es un ticker y la primera fila es el encabezado. Las filas son observaciones. Si existe una columna de fecha, se excluye del cálculo. Se reconocen los nombres `date`, `fecha`, `datetime`, `timestamp`, `dates`, `fechas`, `dia` y `día`. También se excluye la primera columna cuando sus valores son fechas, y una columna sin nombre cuando es un índice de fila.

Separadores admitidos: coma, punto y coma o tabulador. Con punto y coma se acepta el decimal con coma (`0,01`). Un valor con `%` se rechaza para no interpretar un 1% como un retorno de 100%.

Se exigen al menos 2 observaciones, el mínimo para una covarianza muestral. Para un resultado estable conviene un historial bastante más largo. Se rechazan celdas vacías, texto, `NaN` e infinitos. Las fechas duplicadas y los tickers duplicados también se rechazan. El archivo se lee en memoria, con un tope de 5 MB y de 500 activos.

Ejemplo abreviado de `examples/returns.csv`:

```csv
date,NVDA,AAPL,MSFT,GOOGL,AMZN,META,JPM,XOM
2024-01-02,0.00525660,0.01838698,-0.02588076,-0.00952935,0.01023123,0.01419071,0.00716484,-0.00966699
2024-01-03,-0.01087981,-0.00876857,-0.00409146,0.01000521,0.00532495,0.00156379,-0.01597973,-0.00149856
```

El archivo de ejemplo tiene 252 sesiones y 8 tickers, así que `max_weight=0.15` es factible (`8 * 0.15 = 1.20`).

### Arquitectura interna del MVP

```mermaid
flowchart LR
    cliente[Cliente] -->|POST multipart| api[FastAPI]
    api --> parser[Parser CSV]
    parser --> motor[Markowitz SLSQP]
    motor --> api
    api -->|JSON| cliente
```

```text
app/
├── main.py                          # aplicación, /health y errores de dominio
├── api/routes/optimizer.py          # POST /optimize-portfolio
├── services/portfolio_optimizer.py  # momentos, factibilidad y SLSQP
├── utils/csv_parser.py              # CSV en memoria
├── schemas/portfolio.py             # contrato de salida
└── core/                            # constantes y excepciones
tests/                               # motor, parser y API
examples/returns.csv
Dockerfile
render.yaml
```

La matemática no importa FastAPI. La ruta lee el archivo, el parser devuelve un `DataFrame` y el servicio devuelve el diccionario de pesos.

### Contrato HTTP

`POST /optimize-portfolio`

`Content-Type: multipart/form-data`

| Campo | Tipo | Regla |
| --- | --- | --- |
| `file` | CSV | Retornos diarios con el ticker en el encabezado |
| `risk_level` | float | Mayor que cero |
| `max_weight` | float | En el intervalo `(0, 1]` |

`GET /health` responde `{"status": "ok"}`. La documentación interactiva está en `/docs`.

Códigos de error:

| Código | Cuándo |
| --- | --- |
| 400 | Archivo vacío, ilegible, con fechas duplicadas, tickers duplicados o mayor de 5 MB |
| 422 | Parámetros fuera de rango, datos no numéricos, universo imposible o riesgo inalcanzable |
| 500 | Fallo no atribuible a la entrada. La respuesta no incluye el traceback |

Cuerpo de error: `{"detail": "explicación del problema"}`.

### Ejemplo verificado

Con `examples/returns.csv`, `risk_level=1.0` y `max_weight=0.15`, el riesgo no limita la solución: la volatilidad del óptimo queda en 0.071622, por debajo de 1.0. El tope de peso sí limita. El resultado, calculado por el optimizador sobre ese archivo, es:

```json
{
  "optimal_portfolio": {
    "NVDA": 0.15,
    "AAPL": 0.15,
    "MSFT": 0.15,
    "GOOGL": 0.15,
    "AMZN": 0.15,
    "META": 0.15,
    "JPM": 0.1,
    "XOM": 0.0
  }
}
```

Los ocho tickers de entrada están en la respuesta, incluido el peso cero. La suma es 1. El retorno esperado anualizado de esa cartera, con la misma convención de 252 días, es 0.100984.

```bash
curl -X POST "http://localhost:8000/optimize-portfolio" \
  -F "file=@examples/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

En PowerShell, si `curl` apunta al alias de `Invoke-WebRequest`, usa `curl.exe` con los mismos argumentos.

Esa llamada se ejecutó contra Uvicorn en `http://127.0.0.1:8000`. `/health` respondió `{"status":"ok"}`, `/docs` respondió 200 y el POST devolvió el JSON de arriba.

### Pruebas ejecutadas

Entorno local: Python 3.12.16 y las versiones fijadas en `requirements.txt`.

```text
.\.venv\Scripts\python.exe -m pytest
32 passed in 0.29s
```

Cubren suma de pesos, pesos no negativos, techo `max_weight`, volatilidad dentro de `risk_level`, tickers de entrada completos, universo que no puede sumar 1, `NaN` e infinitos, muestra demasiado corta, riesgo mínimo por encima del límite, series duplicadas (covarianza singular), el caso de dos activos contra una grilla y el caso de tres activos contra carteras aleatorias factibles. En la API: petición válida, archivo ausente, parámetros inválidos, CSV vacío o malformado, archivo demasiado grande, `/health` y `/docs`.

Los datos de prueba son sintéticos y deterministas.

### Instalación y ejecución

Linux o macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

En esta máquina el intérprete 3.12 se instaló con `uv` y el entorno quedó en `.venv`. El servicio escucha en el puerto 8000 salvo que se defina `PORT` al arrancar el contenedor.

### Docker

La imagen usa `python:3.12-slim`, instala `requirements.txt`, copia `app/`, escucha en `0.0.0.0` y toma el puerto de `PORT` (8000 si no existe). El proceso corre con un usuario sin privilegios.

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

Estado de la verificación: en esta máquina `docker` no está instalado, así que la imagen no se construyó aquí. El `Dockerfile` queda listo para ese comando.

## Pregunta 2. Arquitectura para producción

El MVP es una imagen Docker con una API síncrona. En producción el mismo contenedor pasa a ECS Fargate y se le agregan entrada, cola, archivos, observabilidad y despliegue automatizado. Kubernetes no hace falta para llegar a ese punto.

```mermaid
flowchart TB

    subgraph CLIENT["1. CLIENTES Y ENTRADA"]
        direction LR
        USER["Clientes / Frontend"]
        FRONT["Next.js<br/>Portal opcional"]
        APIGW["Amazon API Gateway"]
        ALB["Application Load Balancer"]
        USER --> FRONT
        FRONT --> APIGW
        APIGW --> ALB
    end

    subgraph COMPUTE["2. PROCESAMIENTO"]
        direction LR
        API["Amazon ECS Fargate<br/>FastAPI"]
        QUEUE["Amazon SQS<br/>Cola de trabajos"]
        WORKER["Amazon ECS Fargate<br/>Optimization Workers"]
        ENGINE["Markowitz Engine<br/>NumPy + SciPy"]

        ALB --> API
        API --> ENGINE
        API --> QUEUE
        QUEUE --> WORKER
        WORKER --> ENGINE
    end

    subgraph DATA["3. ALMACENAMIENTO Y CACHE"]
        direction LR
        S3[("Amazon S3<br/>CSV y archivos")]
        REDIS[("ElastiCache Redis<br/>Cache")]
        DB[("DynamoDB<br/>Estado y resultados")]

        API --> S3
        API <--> REDIS
        WORKER --> S3
        WORKER --> DB
        API <--> DB
    end

    subgraph OBS["4. OBSERVABILIDAD Y SEGURIDAD"]
        direction LR
        CW["Amazon CloudWatch<br/>Logs, métricas y alertas"]
        IAM["AWS IAM<br/>Control de acceso"]
        SM["Secrets Manager<br/>Gestión de secretos"]
    end

    API -.-> CW
    WORKER -.-> CW
    IAM -.-> API
    SM -.-> API

    subgraph CICD["5. CI/CD E INFRAESTRUCTURA"]
        direction LR
        GH["GitHub Repository"]
        ACTIONS["GitHub Actions<br/>Tests + Build"]
        ECR[("Amazon ECR<br/>Container Registry")]
        DEPLOY["ECS Deployment"]

        GH --> ACTIONS
        ACTIONS --> ECR
        ECR --> DEPLOY
        DEPLOY -.-> API
        DEPLOY -.-> WORKER
    end

    classDef client fill:#1e3a5f,stroke:#60a5fa,color:#fff
    classDef compute fill:#164e3b,stroke:#34d399,color:#fff
    classDef storage fill:#713f12,stroke:#fbbf24,color:#fff
    classDef ops fill:#4c1d95,stroke:#a78bfa,color:#fff
    classDef cicd fill:#374151,stroke:#9ca3af,color:#fff

    class USER,FRONT,APIGW,ALB client
    class API,QUEUE,WORKER,ENGINE compute
    class S3,REDIS,DB storage
    class CW,IAM,SM ops
    class GH,ACTIONS,ECR,DEPLOY cicd
```

| Capa | Tecnología | Responsabilidad |
| --- | --- | --- |
| Entrada | Amazon API Gateway | Exposición, autenticación, cuotas y rate limiting |
| Balanceo | Application Load Balancer | Reparte el tráfico entre tareas de la API |
| API | FastAPI en ECS Fargate | Valida la petición y resuelve las optimizaciones cortas |
| Imágenes | Docker y Amazon ECR | Construye y versiona el artefacto |
| Trabajos largos | Amazon SQS y workers en Fargate | Separa las optimizaciones pesadas de la petición HTTP |
| Archivos | Amazon S3 | CSV temporal, con cifrado y caducidad |
| Caché | ElastiCache for Redis | Reutiliza un resultado cuando la entrada es equivalente |
| Estado | Amazon DynamoDB | Guarda el estado del trabajo asíncrono y el resultado para consultarlo después |
| Identidad | IAM y Secrets Manager | Permisos mínimos y secretos fuera del repositorio |
| Observabilidad | CloudWatch | Logs, latencia, errores, duración del solver y alarmas |
| CI/CD | GitHub Actions | Pruebas, imagen y despliegue |
| Frontend opcional | Next.js | Carga de CSV y visualización. Sin lógica financiera propia |

Flujo:

1. El cliente llama a la API o usa el frontend.
2. API Gateway aplica identidad, cuota y límite de tamaño.
3. El balanceador entrega la petición a una tarea FastAPI.
4. FastAPI valida parámetros y CSV. Si el archivo debe conservarse, va a S3 con vida corta y acceso restringido.
5. Una optimización del tamaño de esta prueba se responde en la misma petición.
6. Un universo grande se publica en SQS y lo procesa un worker. DynamoDB guarda el estado y el resultado para que el cliente los consulte con el identificador de la solicitud.
7. CloudWatch recoge logs y métricas. GitHub Actions corre las pruebas, publica la imagen en ECR y actualiza el servicio.

Decisiones:

- **ECS Fargate** ejecuta el contenedor del MVP sin administrar servidores ni un plano de control. Para un solo servicio de cálculo es más simple de operar que un clúster Kubernetes.
- **SQS** desacopla la recepción del cálculo largo y permite reintentos sin perder la petición.
- **S3** guarda archivos grandes con cifrado y una regla de borrado. El MVP, de hecho, no necesita disco.
- **Redis** evita repetir un mismo CSV y los mismos parámetros. La clave tiene que incluir la versión del algoritmo para no servir un resultado viejo.
- **DynamoDB** guarda el estado de los trabajos asíncronos y el portafolio resultante, sin administrar un servidor de bases de datos.
- **CloudWatch** concentra logs, la latencia de `/optimize-portfolio`, la tasa de `422` y el tiempo de SLSQP.
- **IAM y Secrets Manager** evitan llaves dentro de la imagen. La tarea solo puede escribir en su prefijo de S3 y consumir su cola.
- **GitHub Actions y ECR** son el camino desde el `pytest` de este repositorio hasta la imagen que corre en Fargate. El workflow `.github/workflows/test.yml` ya ejecuta las pruebas en cada push; el paso de publicar la imagen se agrega al salir de la cuenta de AWS.
- **Next.js** es opcional. Sirve para que un cliente cargue el CSV y vea los pesos. El cálculo sigue viviendo solo en la API.

**Por qué no Kubernetes al inicio.** EKS compensa cuando hay muchos servicios, políticas de despliegue propias y un equipo que ya lo opera. Aquí la unidad de despliegue es un contenedor stateless. Fargate cubre el escalado horizontal de la API y de los workers. EKS se reconsidera si aparecen varios servicios con necesidades distintas de red, afinidad o malla.

Escalado: la API escala por CPU y por peticiones concurrentes. El worker escala por la profundidad de la cola. El solver es CPU-bound y stateless, así que dos tareas no comparten memoria. Los límites de 5 MB y de 500 activos del MVP se mantienen en el borde para que una petición no ocupe un worker indefinidamente.

Seguridad y operación que pasan a ser obligatorias fuera del MVP: autenticación por cliente, cuotas, cifrado en tránsito y en reposo, análisis del archivo antes de parsearlo, identificador de solicitud, idempotencia de los trabajos, borrado automático de los CSV, versionado del algoritmo y auditoría de los pesos devueltos.

El frontend comercial, si se construye, tendría sesión, carga de CSV, los dos parámetros, la tabla de pesos, el retorno y la volatilidad estimados, y el historial. Consumiría esta API y no reimplementaría el optimizador.

## Limitaciones

- El resultado depende de la media y la covarianza muestrales. No hay shrinkage, Black-Litterman ni vistas externas.
- La anualización por 252 asume retornos i.i.d. y no compone el retorno.
- Solo hay posiciones largas y la cartera suma 1. No hay liquidez, lotes, costes ni cardinalidad.
- La petición es síncrona. Un universo cercano al tope de 500 activos puede tardar más de lo cómodo para un proxy HTTP.
- No hay autenticación, persistencia ni cuotas: cualquiera que alcance la URL puede llamar al servicio.
- La imagen Docker está definida y no fue construida en este entorno.

## Mejoras siguientes

- Shrinkage de la covarianza o un objetivo de máximo Sharpe si el producto deja de pedir “máximo retorno bajo un techo de riesgo”.
- CVaR cuando el riesgo que importa es la cola.
- Trabajos asíncronos, tal como están descritos en la arquitectura de producción.
- Intervalos de confianza de los pesos y un aviso cuando el historial es corto.
- Pruebas de carga sobre el contenedor ya publicado.

## Ramas

`main` es producción, `dev` integra el trabajo y `feat/markowitz-optimizer` contiene los commits de esta entrega. El historial de la feature separa la base, el parser, el motor, el endpoint, la imagen, la integración continua y esta documentación.

## Licencia

MIT. Ver [LICENSE](LICENSE).
