# Portfolio Optimizer API

API REST en Python que estima un portafolio óptimo a partir de retornos diarios. Esta entrega cubre las dos preguntas de la prueba: desarrollo del servicio y propuesta de arquitectura para producción.

## Pregunta 1. Servicio de optimización

### Tecnologías

| Tecnología | Uso |
|---|---|
| Python 3.12 | Lenguaje |
| FastAPI + Uvicorn | API REST |
| Pandas + NumPy | Lectura y cálculo financiero |
| SciPy (SLSQP) | Optimización con restricciones |
| Pytest + HTTPX | Pruebas |
| Docker | Contenedor |
| Render | Despliegue |

### Modelo de optimización: Markowitz

Se utiliza el modelo de media-varianza de Markowitz para maximizar el retorno esperado anualizado, sujeto a un límite de volatilidad y restricciones de peso.

Se eligió porque permite utilizar la media y covarianza de los retornos, expresar directamente las restricciones solicitadas y explicar matemáticamente el resultado. SciPy SLSQP permite resolver el problema con restricciones de igualdad y desigualdad.

Primero se calcula el portafolio de mínima varianza. Si su volatilidad supera `risk_level`, no existe una solución factible y la API responde `422`.

### Fórmulas

Retorno medio diario y anualizado:

$$
\mu_i = \frac{1}{T}\sum_{t=1}^{T}r_{t,i}
$$

$$
\mu_{\mathrm{annual}} = 252\mu
$$

Covarianza diaria y anualizada:

$$
\Sigma = \mathrm{Cov}(R)
$$

$$
\Sigma_{\mathrm{annual}} = 252\Sigma
$$

Volatilidad anualizada del portafolio:

$$
\sigma_p = \sqrt{w^T\Sigma_{\mathrm{annual}}w}
$$

Objetivo:

$$
\max_w \quad \mu_{\mathrm{annual}}^T w
$$

Restricciones:

$$
w^T\Sigma_{\mathrm{annual}}w \leq risk\_level^2
$$

$$
\sum_{i=1}^{n}w_i = 1
$$

$$
0 \leq w_i \leq max\_weight
$$

Se utiliza una anualización de 252 días bursátiles. La covarianza es muestral. Los pesos deben sumar 1, ser no negativos, respetar el máximo por activo y cumplir el límite de volatilidad. Se aplican tolerancias numéricas y se validan nuevamente los pesos después del redondeo.

### Parámetros de entrada

| Campo | Tipo | Descripción |
|---|---|---|
| `file` | CSV | Retornos diarios; cada columna representa un ticker |
| `risk_level` | float | Volatilidad anualizada máxima, expresada como decimal |
| `max_weight` | float | Peso máximo por activo, entre 0 y 1 |

**Supuestos y validaciones:**
- Los retornos se reciben en decimal: `0.01` equivale a 1%.
- Se requieren al menos 2 observaciones y suficientes activos para cumplir el peso máximo.
- Se rechazan datos vacíos, no numéricos, infinitos, tickers duplicados y fechas duplicadas.
- Se admiten separadores coma, punto y coma y tabulador.
- Límites del archivo: 5 MB y 500 activos.

Ejemplo: con `max_weight=0.15` se necesitan al menos 7 activos para poder invertir el 100% del capital.

### Arquitectura del MVP

El MVP procesa la solicitud de forma síncrona: FastAPI recibe el CSV, el parser valida los datos y el motor Markowitz calcula los pesos. No requiere base de datos ni cola de trabajos.

```mermaid
flowchart LR
    A[Cliente] -->|POST multipart/form-data| B[FastAPI]
    B --> C[Parser CSV]
    C --> D[Markowitz + SLSQP]
    D --> B
    B -->|JSON| A
```

### API REST

**`POST /optimize-portfolio`**

Content-Type: `multipart/form-data`

Ejemplo:

```bash
curl -X POST "http://localhost:8000/optimize-portfolio" \
  -F "file=@examples/returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

Respuesta:

```json
{
  "optimal_portfolio": {
    "NVDA": 0.15,
    "AAPL": 0.15,
    "MSFT": 0.15
  }
}
```

Los pesos anteriores son ilustrativos; la respuesta real depende del CSV recibido.

**Endpoints auxiliares**
- `GET /health`: estado del servicio.
- `GET /docs`: documentación interactiva.

**Códigos de respuesta**
- `400`: archivo vacío, ilegible o que supera el tamaño permitido.
- `422`: parámetros inválidos, datos incorrectos o problema de optimización no factible.
- `500`: error inesperado.

### Pruebas y ejecución

Las pruebas reportadas cubren restricciones de pesos y riesgo, datos inválidos, universos infactibles, endpoint, health check y documentación.

```text
32 passed
```

Ejecutar localmente:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

En Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Docker:

```bash
docker build -t portfolio-optimizer .
docker run --rm -p 8000:8000 portfolio-optimizer
```

### Despliegue

El contenedor está publicado en Render.

- **URL pública:** https://portfolio-optimizer-api-ft56.onrender.com/
- **Health check:** https://portfolio-optimizer-api-ft56.onrender.com/health
- **Documentación:** https://portfolio-optimizer-api-ft56.onrender.com/docs

Se comprobó con `GET /health` y con `POST /optimize-portfolio` usando `examples/returns.csv`, `risk_level=1.0` y `max_weight=0.15`.

---

## Pregunta 2. Arquitectura para producción

El MVP es una API síncrona. Para producción se propone evolucionar hacia una arquitectura desacoplada en AWS, donde la API y los procesos de optimización puedan escalar de manera independiente.

### Diagrama propuesto

```mermaid
flowchart TB
    subgraph ENTRY["Entrada"]
        CLIENT["Clientes / Frontend opcional"]
        APIGW["API Gateway"]
        ALB["Application Load Balancer"]
        CLIENT --> APIGW --> ALB
    end

    subgraph COMPUTE["Procesamiento"]
        API["FastAPI - ECS Fargate"]
        SQS["Amazon SQS"]
        WORKER["Workers - ECS Fargate"]
        ENGINE["Motor Markowitz"]
        ALB --> API
        API --> ENGINE
        API --> SQS --> WORKER --> ENGINE
    end

    subgraph DATA["Datos"]
        S3[("Amazon S3<br/>Archivos CSV")]
        DB[("DynamoDB<br/>Estados y resultados")]
        REDIS[("ElastiCache Redis<br/>Caché opcional")]
        API --> S3
        WORKER --> S3
        WORKER --> DB
        API <--> DB
        API <--> REDIS
    end

    subgraph OPS["Operación"]
        CW["CloudWatch"]
        IAM["IAM"]
        SM["Secrets Manager"]
    end
    API -.-> CW
    WORKER -.-> CW
    IAM -.-> API
    SM -.-> API

    subgraph CICD["CI/CD"]
        GH["GitHub"]
        ACTIONS["GitHub Actions"]
        ECR[("Amazon ECR")]
        ECS["Despliegue ECS"]
        GH --> ACTIONS --> ECR --> ECS
        ECS -.-> API
        ECS -.-> WORKER
    end
```

### Componentes principales

| Componente | Responsabilidad |
|---|---|
| API Gateway + ALB | Entrada, políticas y distribución del tráfico |
| ECS Fargate | Ejecutar API y workers en contenedores |
| SQS | Gestionar trabajos asíncronos |
| S3 | Almacenar archivos CSV |
| DynamoDB | Guardar estado y resultados por `job_id` |
| ElastiCache Redis | Caché opcional de cálculos frecuentes |
| ECR + GitHub Actions | Construcción, registro y despliegue de imágenes |
| CloudWatch | Logs, métricas y alertas |
| IAM + Secrets Manager | Permisos y gestión segura de secretos |
| Next.js (opcional) | Portal para cargar archivos y consultar resultados |

### Flujo asíncrono

1. El cliente envía el CSV a FastAPI.
2. La API almacena el archivo en S3 y crea un `job_id`.
3. El trabajo se publica en SQS.
4. Un worker ejecuta la optimización.
5. El resultado y el estado se guardan en DynamoDB.
6. El cliente consulta el resultado mediante `GET /jobs/{job_id}`.

Este flujo permite atender solicitudes sin mantener abierta una conexión mientras se ejecuta el cálculo. El endpoint de consulta y el procesamiento asíncrono son parte de la arquitectura propuesta, no del MVP actual.

### Escalabilidad y decisiones técnicas

- **Escalabilidad independiente:** API y workers pueden aumentar o reducir sus tareas según la demanda y la profundidad de SQS.
- **Seguridad:** autenticación de clientes, cuotas, límites de carga, cifrado, IAM de mínimo privilegio y secretos fuera del repositorio.
- **Observabilidad:** CloudWatch centraliza logs, métricas de latencia, errores y duración de las optimizaciones.
- **CI/CD:** GitHub Actions ejecuta pruebas, construye la imagen Docker, la publica en ECR y despliega en ECS.
- **Orquestación:** se propone ECS Fargate en lugar de Kubernetes para reducir la carga operativa. EKS podría evaluarse si la plataforma crece y requiere capacidades avanzadas de Kubernetes.

### Estado: implementado vs. propuesto

| Implementado en el MVP | Propuesto para producción |
|---|---|
| FastAPI y motor Markowitz | API Gateway y ALB |
| Endpoint síncrono | SQS y workers asíncronos |
| Validación de CSV | S3 y DynamoDB |
| Pruebas automatizadas | Redis y escalado independiente |
| Dockerfile y configuración de despliegue | ECS Fargate, ECR y observabilidad AWS |

## Limitaciones y mejoras futuras

- La calidad del resultado depende de las estimaciones históricas de retorno y covarianza.
- No se modelan posiciones cortas, costos de transacción, liquidez ni restricciones por sector.
- Se pueden evaluar shrinkage de covarianza, Black-Litterman o CVaR según las necesidades del producto.
- Para universos grandes o cálculos prolongados, se recomienda procesamiento asíncrono y pruebas de carga.
- Antes de producción se deben incorporar autenticación, cuotas, auditoría y políticas de retención de archivos.
