# Funciones comunes de los scripts de evidencia.
paso() { echo "\$ $*"; eval "$*"; echo; }
titulo() { echo; echo "=================== $* ==================="; }
esperar_url() { for _ in $(seq 1 "${2:-120}"); do curl -fsS -m 3 "$1" >/dev/null 2>&1 && return 0; sleep 1; done; echo "TIMEOUT esperando $1"; return 1; }
