from datetime import date, datetime
from zoneinfo import ZoneInfo

# Calendario oficial Enero 2027 (feriados bolsa EE.UU.: Viernes 1 Ene Año Nuevo y Lunes 18 Ene MLK Day)
FERIADOS_EEUU_2027 = {
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
    date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
    date(2027, 11, 25), date(2027, 12, 24),
}

DIAS_ELITE_COMPRA = {
    (1, 4): "Ene Día Hábil #04", (4, 9): "Abr Día Hábil #09", (5, 6): "May Día Hábil #06",
    (5, 10): "May Día Hábil #10", (5, 16): "May Día Hábil #16", (8, 21): "Ago Día Hábil #21",
    (10, 3): "Oct Día Hábil #03", (11, 9): "Nov Día Hábil #09",
}
DIAS_ELITE_VENTA = {
    (2, 17): "Feb Día Hábil #17", (4, 14): "Abr Día Hábil #14", (9, 21): "Sep Día Hábil #21",
    (11, 7): "Nov Día Hábil #07", (12, 19): "Dic Día Hábil #19",
}

def calcular_dia_habil(fecha_obj: date) -> int:
    if fecha_obj.weekday() >= 5 or fecha_obj in FERIADOS_EEUU_2027:
        return 0
    cont = 0
    for d in range(1, fecha_obj.day + 1):
        cand = date(fecha_obj.year, fecha_obj.month, d)
        if cand.weekday() < 5 and cand not in FERIADOS_EEUU_2027:
            cont += 1
    return cont

def mostrar_radar_en_vivo(riesgo_max_usd: float = 25.0):
    ahora_ny = datetime.now(ZoneInfo("America/New_York"))
    hoy = ahora_ny.date()
    dh = calcular_dia_habil(hoy)

    print("\n==========================================================================================")
    print(f"  QUANTENGINE-CME — RADAR DIARIO EN VIVO PARA NINJATRADER (NNQ / NES)")
    print(f"  Fecha NY: {ahora_ny.strftime('%Y-%m-%d %H:%M:%S')} | Día Hábil del Mes: #{dh:02d}")
    print("==========================================================================================")

    if dh == 0:
        print("  [ESTADO MERCADO]: Fin de semana o Feriado CME. No hay sesión regular.")
    else:
        clave = (hoy.month, dh)
        if clave in DIAS_ELITE_COMPRA:
            print(f"  [ALERTA MOTOR 3 - ESTACIONAL]: ¡HOY ES {DIAS_ELITE_COMPRA[clave]}! -> COMPRAR NNQ 09:30 NY (Cierre 11:59 NY)")
        elif clave in DIAS_ELITE_VENTA:
            print(f"  [ALERTA MOTOR 3 - ESTACIONAL]: ¡HOY ES {DIAS_ELITE_VENTA[clave]}! -> VENDER NNQ 09:30 NY (Cierre 11:59 NY)")
        else:
            print("  [MOTOR 3 - ESTACIONAL]: Hoy no es fecha élite de calendario.")

    print("\n  [CHECKLIST DIARIO ANTES DE ABRIR WALL STREET (09:29 NY)]")
    print("   1. Motor 1 (Semanal Lunes->Viernes): Si es Lunes, esperar subida >= +1.50 ATR desde apertura semanal.")
    print("   2. Motor 6 (Rango Contenido 09:30): Si Asia > 0.60 ATR + Londres dentro de Asia (Vol < 1.2x) -> Entrar a favor Sem/Mes/Trim.")
    print("   3. Motor 2 (Momentum 10:00 NY)    : Esperar vela 09:30-09:59 NY cierre en 25% extremo + CVD + EMA200 + Sem/Mes/Trim.")
    print("   4. Motor 7A / 7B (2da Ruptura NY) : Si rompe Pre-NY -> cierra adentro -> 2da ruptura a favor Sem/Mes/Trim (Directa SL 0.55 ATR o Relleno FVG SL 0.65 ATR).")

    print("\n  [PRÓXIMAS FECHAS ÉLITE MOTOR 3 EN ENERO - ABRIL 2027]")
    for f_txt, desc in [
        ("Jueves 07 Ene 2027", "Ene Día Hábil #04 -> COMPRA 09:30 a 11:59 NY (SL Mínimo Ayer tope 1 ATR)"),
        ("Miérc. 24 Feb 2027", "Feb Día Hábil #17 -> VENTA  09:30 a 11:59 NY (SL Máximo Ayer tope 1 ATR)"),
        ("Martes 13 Abr 2027", "Abr Día Hábil #09 -> COMPRA 09:30 a 11:59 NY (SL Mínimo Ayer tope 1 ATR)"),
        ("Martes 20 Abr 2027", "Abr Día Hábil #14 -> VENTA  09:30 a 11:59 NY (SL Máximo Ayer tope 1 ATR)"),
    ]:
        print(f"     * {f_txt}: {desc}")

    print(f"\n  [GESTIÓN DE RIESGO NINJATRADER E-NANO]: Riesgo máx/op: ${riesgo_max_usd:.2f} USD | NNQ = $0.20/pt ($0.05/tick)")
    print("==========================================================================================\n")

if __name__ == "__main__":
    mostrar_radar_en_vivo(riesgo_max_usd=25.0)
