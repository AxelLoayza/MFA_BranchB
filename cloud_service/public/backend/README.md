# Public Backend - Cloud Gateway

Este backend actua como gateway de nube para el proyecto biometrico. Recibe solicitudes desde el backend del cliente, valida identidad/tenant/sesion y persiste el template biometrico final en MongoDB.

## Flujo Final

1. Flutter captura 5 firmas y las envia al backend del cliente en el puerto 4000.
2. El backend del cliente orquesta la sesion y delega al SDK del cliente.
3. El SDK aplica DTW medoid y genera `master_feature`.
4. El backend publico en la nube recibe el resultado en el puerto 4003.
5. El gateway valida el token, el usuario y el tenant.
6. Si todo es correcto, guarda la plantilla en `biometricprofile`.

## Decisiones de Diseno

- `master_feature` es el nombre definitivo del payload biometrico persistido.
- `samplesUsed` solo indica cuantas firmas participaron en el registro.
- `ARC 0` se usa para el token temporal de enrolamiento.
- `ARC 0.5` se reserva para el token de Google.
- El gateway no hace DTW ni preprocesamiento pesado.
- El gateway no suaviza ni extrae features adicionales.
- El gateway solo valida y persiste.

## Contrato de Entrada

### `POST /enroll`

Headers:

```http
Authorization: Bearer <token-pre-enrolamiento>
Content-Type: application/json
```

Body aceptado:

```json
{
  "master_feature": {
    "dtw_medoid_index": 2,
    "dtw_medoid": [[100.5, 150.3], [101.2, 151.0]],
    "dtw_pairwise_distances": [[0, 1.2], [1.2, 0]],
    "representation_strategy": "dtw_medoid"
  },
  "samplesUsed": 5
}
```

Formas compatibles por retrocompatibilidad:

```json
{
  "biometric_template": { "...": "..." }
}
```

```json
{
  "signatures": [
    { "timestamp": "...", "stroke_points": ["..."], "stroke_duration_ms": 2500 }
  ]
}
```

Validaciones del gateway:

- Token presente y valido.
- Token con ARC pre-enrolamiento valido (`0` o `0.5`).
- Usuario autentico existe.
- Tenant asociado resuelto correctamente.
- Payload biometrico presente.
- Si se envia `signatures`, deben ser exactamente 5.

## Persistencia

La plantilla se guarda en la coleccion `biometricprofile` con estos campos principales:

- `userId`
- `tenantId`
- `authTag`
- `iv`
- `masterFeatureEncrypted`
- `samplesUsed`
- `modelVersion`

Ademas, el usuario queda referenciado con `biometricTemplate` para marcar que el enrolamiento termino.

### Modelo real de persistencia

La persistencia actual en MongoDB ya separa tres niveles:

- `BiometricProfile` guarda la plantilla maestra cifrada y el resumen persistente del enrolamiento.
- `User.biometricTemplate` guarda una referencia corta y denormalizada para acceso rapido.
- `ArcSession` guarda la trazabilidad de cada sesion ARC, tanto en enrolamiento como en login o step-up.

Eso significa que la instrumentacion nueva debe respetar ese patron: los datos pesados o sensibles van a `BiometricProfile`, el resumen util para consulta rapida va a `User`, y las metricas de decision van a `ArcSession`.

### Que se embebe y que se calcula

**Viene desde el cliente / SDK**

- `userId`
- `tenantId` o `tenantKey` cuando aplique
- `deviceId`
- `appVersion`
- `preprocessVersion`
- `windowMs`
- `captureMode` o `flow`
- `signatures` o `stroke_points`

**Debe calcularlo el servidor**

- `masterFeatureEncrypted`
- `samplesUsed`
- `mean_distance`
- `std_distance`
- `percentile_threshold`
- `threshold_value`
- `frac_truncated`
- `far`, `frr`, `err`
- `risk_level`
- `latency_ms`

### Contrato propuesto para enrolamiento

#### `POST /enroll`

Headers:

```http
Authorization: Bearer <token-pre-enrolamiento>
Content-Type: application/json
```

Body recomendado:

```json
{
  "representation_strategy": "cloud_medoid",
  "metadata": {
    "userId": "U23",
    "tenantId": "tenant-001",
    "tenantKey": "tenant-alpha",
    "deviceId": "device-abc",
    "appVersion": "1.2.0",
    "preprocessVersion": "v3",
    "captureMode": "enrollment",
    "windowMs": 4000
  },
  "signatures": [
    {
      "timestamp": "2026-05-31T10:30:00Z",
      "stroke_points": [
        {"x": 100.5, "y": 150.3, "t": 0, "p": 0.8}
      ],
      "stroke_duration_ms": 2850
    }
  ]
}
```

Campos que no deben venir en el request porque el servidor los calcula:

- `frac_truncated`
- `mean_distance`
- `std_distance`
- `percentile_threshold`
- `threshold_value`
- `far`
- `frr`
- `err`

### Respuesta propuesta para enrolamiento

```json
{
  "status": "success",
  "message": "Biometric profile stored successfully",
  "access_token": "<jwt-final>",
  "token_type": "Bearer",
  "arc": "1.0",
  "amr": ["federated", "biometric"],
  "arcSessionId": "<id>",
  "expires_in": 3600,
  "master_feature": {
    "id": "<profile-id>",
    "samplesUsed": 5,
    "modelVersion": "lstm_v1"
  },
  "metrics": {
    "genuine_count": 5,
    "usable_samples": 5,
    "mean_distance": 0.184,
    "std_distance": 0.052,
    "percentile_threshold": 91,
    "threshold_value": 0.5017,
    "frac_truncated": 0.075,
    "mean_duration_ms": 2410,
    "mean_points": 312
  },
  "policy": {
    "group": "medium",
    "fallback_used": false,
    "modelVersion": "lstm_v1",
    "preprocessVersion": "v3"
  }
}
```

### Contrato propuesto para login / step-up

#### `POST /step-up`

Headers:

```http
Authorization: Bearer <token-arc-0.5>
Content-Type: application/json
```

Body recomendado:

```json
{
  "timestamp": "2026-05-31T11:00:00Z",
  "stroke_points": [
    {"x": 100.5, "y": 150.3, "t": 0, "p": 0.8}
  ],
  "stroke_duration_ms": 4000,
  "metadata": {
    "userId": "U23",
    "tenantId": "tenant-001",
    "deviceId": "device-abc",
    "appVersion": "1.2.0",
    "preprocessVersion": "v3",
    "windowMs": 4000,
    "flow": "login"
  }
}
```

#### Respuesta propuesta para login

```json
{
  "status": "accepted",
  "decision": "accept",
  "access_token": "<jwt-final>",
  "arc": "1.0",
  "amr": ["federated", "biometric"],
  "arcSessionId": "<id>",
  "expires_in": 3600,
  "threshold_used": 0.5017,
  "score": 0.432,
  "metrics": {
    "far_estimate": 0.064,
    "frr_estimate": 0.133,
    "err_estimate": 0.098,
    "latency_ms": 148,
    "score_margin": 0.069
  },
  "policy": {
    "group": "long",
    "fallback_used": true,
    "modelVersion": "lstm_v1",
    "preprocessVersion": "v3"
  },
  "meta": {
    "confidence": 0.91,
    "reason": "biometric_passed"
  }
}
```

### Como guardar las metricas en MongoDB

La recomendacion es mantener el esquema actual y agregar solo lo necesario:

- En `BiometricProfile`:
  - `samplesUsed`
  - `modelVersion`
  - `lastUpdated`
  - opcionalmente un resumen compacto de calidad de enrolamiento si se decide guardar historico
- En `User.biometricTemplate`:
  - `biometricProfileId`
  - `modelVersion`
  - `samplesUsed`
  - `enrolledAt`
- En `ArcSession`:
  - `result`
  - `reason`
  - `confidence`
  - `distance`
  - `threshold`
  - `source`
  - `tenantId`
  - `tenantKey`
  - `userAgent`
  - `ip`

Con esto, el contrato queda alineado con la persistencia real y no obliga al cliente a calcular metadatos que solo el servidor puede derivar.

## Implementacion Tecnica (Rama Estable)

Esta seccion traduce el contrato a cambios aplicables en codigo sin romper compatibilidad.

### 1) Esquema tecnico por endpoint

#### 1.1 `POST /enroll` (request)

Regla: mantener compatibilidad con payloads actuales (`master_feature`, `biometric_template`, `signatures`) y aceptar `metadata` opcional.

```json
{
  "type": "object",
  "properties": {
    "representation_strategy": { "type": "string" },
    "metadata": {
      "type": "object",
      "properties": {
        "userId": { "type": "string" },
        "tenantId": { "type": "string" },
        "tenantKey": { "type": "string" },
        "deviceId": { "type": "string" },
        "appVersion": { "type": "string" },
        "preprocessVersion": { "type": "string" },
        "captureMode": { "type": "string", "enum": ["enrollment", "login", "step-up"] },
        "windowMs": { "type": "number", "minimum": 0 }
      },
      "additionalProperties": true
    },
    "master_feature": { "type": ["object", "array"] },
    "biometric_template": { "type": ["object", "array"] },
    "signatures": { "type": "array" },
    "samplesUsed": { "type": "number", "minimum": 1 }
  },
  "additionalProperties": true
}
```

#### 1.2 `POST /step-up` (request)

Regla: `metadata` solo contextual; score/umbral/metricas no deben llegar desde cliente.

```json
{
  "type": "object",
  "required": ["timestamp", "stroke_points", "stroke_duration_ms"],
  "properties": {
    "timestamp": { "type": "string" },
    "stroke_points": { "type": "array", "minItems": 1 },
    "stroke_duration_ms": { "type": "number", "minimum": 0 },
    "metadata": {
      "type": "object",
      "properties": {
        "userId": { "type": "string" },
        "tenantId": { "type": "string" },
        "deviceId": { "type": "string" },
        "appVersion": { "type": "string" },
        "preprocessVersion": { "type": "string" },
        "windowMs": { "type": "number" },
        "flow": { "type": "string" }
      },
      "additionalProperties": true
    }
  }
}
```

#### 1.3 `POST /step-up` (response)

Regla: incluir decision y trazabilidad, sin exponer secretos de plantilla.

```json
{
  "status": "accepted",
  "decision": "accept",
  "score": 0.432,
  "threshold_used": 0.5017,
  "metrics": {
    "far_estimate": 0.064,
    "frr_estimate": 0.133,
    "err_estimate": 0.098,
    "latency_ms": 148
  },
  "policy": {
    "group": "medium",
    "fallback_used": false,
    "modelVersion": "lstm_v1",
    "preprocessVersion": "v3"
  }
}
```

### 2) Extension de modelos Mongo (minima y compatible)

No reemplazar campos actuales; agregar campos nuevos opcionales.

#### 2.1 `BiometricProfile`

Campos nuevos propuestos (opcionales):

- `enrollmentMetrics` (objeto):
  - `genuineCount`, `usableSamples`
  - `meanDistance`, `stdDistance`
  - `percentileThreshold`, `thresholdValue`
  - `fracTruncated`, `meanDurationMs`, `meanPoints`
- `captureContext` (objeto):
  - `deviceId`, `appVersion`, `preprocessVersion`, `windowMs`

#### 2.2 `ArcSession`

Campos nuevos propuestos (opcionales):

- `score` (Number)
- `decision` (String: `accept`/`reject`)
- `latencyMs` (Number)
- `riskLevel` (String)
- `metrics` (objeto compacto):
  - `farEstimate`, `frrEstimate`, `errEstimate`, `scoreMargin`
- `policy` (objeto):
  - `group`, `fallbackUsed`, `modelVersion`, `preprocessVersion`

Nota: `ArcSession` ya tiene `distance`, `threshold`, `confidence`, `result`, `reason`; estos se mantienen y no se duplican semanticas.

#### 2.3 `User.biometricTemplate`

Mantener actual y agregar solo si se necesita:

- `group` (short|medium|long)
- `preprocessVersion`

### 3) Plan de aplicacion por fases

#### Fase A - Instrumentacion (sin cambiar decision)

1. Guardar `metadata` opcional en contexto de request.
2. Persistir metricas calculadas en `ArcSession` y `BiometricProfile`.
3. Mantener misma logica de aceptacion/rechazo.

Objetivo: visibilidad sin riesgo funcional.

#### Fase B - Rama estable de inferencia

1. Habilitar flag de entorno: `BIOMETRIC_STABLE_FLOW=true`.
2. Si flag activo:
   - usar politica por grupo/percentil cuando exista,
   - fallback global cuando no exista politica estable.
3. Registrar en `ArcSession.policy` si hubo fallback.

Objetivo: probar end-to-end con trazabilidad completa.

#### Fase C - Ajuste por percentiles

1. Cargar thresholds por grupo/usuario desde configuracion persistida.
2. Aplicar solo a cohortes validadas (cortas/medianas inicialmente).
3. Mantener `largas` en fallback hasta tener masa estadistica.

Objetivo: optimizar sin sobreajustar.

### 4) Checklist de codigo para ejecutar el plan

- `src/models/biometricProfile.js`
  - agregar `enrollmentMetrics` y `captureContext` opcionales.
- `src/models/arcSession.js`
  - agregar `score`, `decision`, `latencyMs`, `riskLevel`, `metrics`, `policy` opcionales.
- `src/routes/auth.js`
  - extender `buildArcSessionPayload()` para incluir nuevos campos opcionales.
  - en `/enroll`, persistir resumen de metricas de enrolamiento.
  - en `/step-up`, persistir score/decision/threshold/latencia/policy.
- `src/routes/auth.js` y respuesta API
  - exponer `metrics` y `policy` de forma controlada en respuesta.

### 5) Criterios de aceptacion de la rama estable

- El flujo actual sigue funcionando si no llega `metadata`.
- Se persisten metricas nuevas sin romper documentos existentes.
- `ArcSession` registra decision y threshold en step-up.
- `BiometricProfile` mantiene cifrado actual y agrega solo resumen no sensible.
- Se puede activar/desactivar la logica estable por flag sin redeploy de esquema.

Con esta implementacion, el contrato pasa de propuesta a plan aplicable para inferencia end-to-end en una rama estable.

## Respuesta Exitosa

```json
{
  "success": true,
  "message": "Biometric profile stored successfully",
  "access_token": "<jwt-final>",
  "token_type": "Bearer",
  "arc": "1.0",
  "amr": ["federated", "biometric"],
  "arcSessionId": "<id>",
  "expires_in": 3600,
  "biometricProfile": {
    "id": "<profile-id>",
    "userId": "<user-id>",
    "tenantId": "<tenant-id>",
    "samplesUsed": 5,
    "modelVersion": "lstm_v1"
  }
}
```

## Endpoints Principales

- `POST /auth/google/verify` - Verificacion de Google y emision de ARC 0.5.
- `POST /auth/google/exchange` - Intercambio de authorization code.
- `POST /enroll` - Enrolamiento biometrico y persistencia del template.
- `GET /me` - Usuario actual desde JWT del servidor.

## Configuracion

Variables importantes:

```env
GOOGLE_CLIENT_ID=
GOOGLE_CLIENT_SECRET=
JWT_PRIVATE_KEY_PATH=
JWT_PUBLIC_KEY_PATH=
JWT_ALGO=RS256
JWT_EXPIRATION_SECONDS=3600
SDK_URL=http://localhost:8000
MONGO_URI=
MONGO_DB_NAME=
BIOMETRIC_SECRET_KEY=
```

## Prueba Rapida

1. Obtener token ARC 0.
2. Enviar `POST /enroll` con `master_feature` y `Authorization: Bearer <token>`.
3. Verificar que la respuesta sea `201`.
4. Revisar que la coleccion `biometricprofile` tenga el nuevo documento.

## Observacion

Este backend no hace DTW. Solo valida identidad y guarda la plantilla biometrica que le entrega el flujo del cliente.
