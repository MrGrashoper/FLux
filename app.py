# =====================================================================
# SISTEMA OPTIMIZADOR "FLux" - INTERFAZ WEB AVANZADA v3.0
# Asignatura: Cálculo Diferencial
# Integrantes: Benjamín Vidal, Constanza Castillo, Martín Barrios
# Docente: Marcelo Andrés Sepúlveda Albornoz
# =====================================================================

import streamlit as st
import matplotlib.pyplot as plt
import time
import psutil
import os

# Configuración inicial de la página web
st.set_page_config(page_title="FLux Engine PRO", page_icon="⚡", layout="wide")

# ---------------------------------------------------------------------
# MÓDULO 1: INGESTA, ABSTRACCIÓN Y CONTEXTO
# ---------------------------------------------------------------------
class DataIngest:
    @staticmethod
    def obtener_datos(tipo_problema):
        if tipo_problema == "Servidores de TI (Carga de CPU)":
            X = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
            Y = [15, 23, 31, 44, 48, 62, 69, 81, 88, 97]
            eje_x, eje_y = "Usuarios Concurrentes", "% Uso CPU"
            contexto = "📌 **Contexto:** Se analiza la saturación de servidores. FLux modela la relación entre el flujo de usuarios y la carga de CPU para predecir puntos de fallo."
        else:
            X = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            Y = [3, 5, 7, 10, 12, 14, 15, 19, 21, 25]
            eje_x, eje_y = "Líneas de Código (x100)", "Bugs Detectados"
            contexto = "📌 **Contexto:** Se analiza la calidad del software. FLux identifica la correlación entre líneas de código y densidad de bugs para optimizar los test unitarios."
        return X, Y, eje_x, eje_y, contexto

# ---------------------------------------------------------------------
# MÓDULO 2: MOTOR DIFERENCIAL (Cálculo Puro)
# ---------------------------------------------------------------------
class CoreOptimizer:
    @staticmethod
    def calcular_funcion_costo(X, Y, w, b):
        n = len(X)
        suma_errores = sum(((w * X[i] + b) - Y[i]) ** 2 for i in range(n))
        return suma_errores / (2 * n)

    @staticmethod
    def calcular_derivadas_parciales(X, Y, w, b):
        n = len(X)
        dw = sum(((w * X[i] + b) - Y[i]) * X[i] for i in range(n))
        db = sum(((w * X[i] + b) - Y[i]) for i in range(n))
        return dw / n, db / n

# ---------------------------------------------------------------------
# MÓDULO 3: CONTROLADOR DE LÍMITES Y CONVERGENCIA
# ---------------------------------------------------------------------
class ConvergenceController:
    @staticmethod
    def verificar_limite(error_anterior, error_actual, tolerancia):
        delta_error = abs(error_anterior - error_actual)
        return delta_error < tolerancia, delta_error

# ---------------------------------------------------------------------
# INTERFAZ GRÁFICA Y LÓGICA DE SEGURIDAD
# ---------------------------------------------------------------------
st.title("⚡ FLux: Motor de Optimización con Monitoreo de Recursos")
st.markdown("---")

# PANEL LATERAL: Configuración del experimento
st.sidebar.header("🎛️ Panel de Control de FLux")
problema_seleccionado = st.sidebar.selectbox(
    "1. Selecciona el caso de estudio:",
    ["Servidores de TI (Carga de CPU)", "Control de Calidad (Bugs en Código)"]
)

# Cargar datos y mostrar contexto dinámico
X, Y, ejex, ejey, contexto = DataIngest.obtener_datos(problema_seleccionado)
st.sidebar.info(contexto)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Hiperparámetros (Seguridad)")
max_iter = st.sidebar.number_input("Máximo de Iteraciones (Límite CPU)", min_value=50, max_value=5000, value=500, step=50)
alpha = st.sidebar.slider("Tasa de Aprendizaje (α)", 0.00001, 0.005, 0.0001, step=0.00001, format="%.5f")
tolerancia = st.sidebar.select_slider("Tolerancia del Límite (ΔJ)", options=[0.01, 0.001, 0.0001, 0.00001])
velocidad = st.sidebar.slider("⏱️ Delay Animación (Seg/paso)", 0.0, 0.2, 0.02, step=0.01)

# DISEÑO DE LA PÁGINA: Dos columnas principales
col_izq, col_der = st.columns([1, 2.5])

with col_izq:
    st.subheader("📚 Sustentación Matemática")
    st.write("Cálculo del gradiente mediante **Derivadas Parciales**:")
    st.latex(r"w = w - \alpha \frac{\partial J}{\partial w}")
    
    st.write("Criterio de parada por **Límite de Convergencia**:")
    st.latex(r"\lim_{n \to \infty} \Delta J = 0")
    
    st.markdown("---")
    boton_entrenar = st.button("🚀 Entrenar CON FLux", use_container_width=True)

with col_der:
    st.subheader("📊 Monitoreo del Aprendizaje en Tiempo Real")
    
    # Columnas fijas para evitar el "sube y baje" de la pantalla
    m1, m2, m3, m4 = st.columns(4)
    metric_iter = m1.empty()
    metric_costo = m2.empty()
    metric_delta = m3.empty()
    metric_cpu = m4.empty()
    
    barra_progreso = st.empty()
    alertas_placeholder = st.empty() # Espacio reservado para avisos de seguridad
    grafico_placeholder = st.empty()

# ACCIÓN: Ejecución del entrenamiento analítico
if boton_entrenar:
    w, b = 0.0, 0.0
    error_anterior = float('inf')
    
    historial_iteraciones = []
    historial_costos = []
    
    # Obtener el proceso actual para medir CPU de este script específicamente
    proceso_actual = psutil.Process(os.getpid())
    
    for iteracion in range(max_iter):
        # 1. Cálculos Matemáticos
        costo_actual = CoreOptimizer.calcular_funcion_costo(X, Y, w, b)
        dw, db = CoreOptimizer.calcular_derivadas_parciales(X, Y, w, b)
        ha_convergido, delta_error = ConvergenceController.verificar_limite(error_anterior, costo_actual, tolerancia)
        
        historial_iteraciones.append(iteracion)
        historial_costos.append(costo_actual)
        
        # 2. Monitoreo de Hardware (Consumo de CPU del proceso)
        uso_cpu = proceso_actual.cpu_percent()
        
        # 3. Actualizar UI
        metric_iter.metric("Iteración", f"{iteracion + 1} / {max_iter}")
        metric_costo.metric("Costo J(w,b)", f"{costo_actual:.4f}")
        metric_delta.metric("Δ Error", f"{delta_error:.6f}" if iteracion > 0 else "N/A")
        metric_cpu.metric("Carga CPU FLux", f"{uso_cpu:.1f}%")
        
        barra_progreso.progress((iteracion + 1) / max_iter)
        
        # 4. REDES DE SEGURIDAD Y DIAGNÓSTICO
        if costo_actual > 1e10:
            alertas_placeholder.error("🚨 **¡EXPLOSIÓN DEL GRADIENTE!** El modelo ha divergido (se descontroló).")
            alertas_placeholder.warning(f"**Diagnóstico:** La tasa de aprendizaje (α = {alpha}) es demasiado alta. El sistema abortó la operación para proteger los recursos del PC. Por favor, baja el valor de α en el panel izquierdo y vuelve a intentar.")
            break
            
        if iteracion == max_iter - 1 and not ha_convergido:
            alertas_placeholder.warning("⚠️ **LÍMITE DE RECURSOS ALCANZADO.** El modelo terminó sus iteraciones pero no llegó al mínimo error óptimo.")
            alertas_placeholder.info("**Sugerencia:** Aumenta el número máximo de iteraciones o ajusta levemente la tasa de aprendizaje.")
        
        # 5. Configuración del lienzo dinámico
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
        fig.patch.set_facecolor('#0f172a')
        
        # Gráfico 1: Ajuste del modelo
        ax1.set_facecolor('#1e293b')
        ax1.scatter(X, Y, color='#00f2ff', s=80, label='Datos Observados', zorder=3)
        linea_y = [w * xi + b for xi in X]
        ax1.plot(X, linea_y, color='#9333ea', linewidth=3, label='Línea de Ajuste', zorder=2)
        ax1.set_xlabel(ejex, color='white')
        ax1.set_ylabel(ejey, color='white')
        ax1.tick_params(colors='white')
        ax1.set_title("Ajuste del Modelo Predictivo", color='white', fontsize=12, fontweight='bold')
        ax1.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white')
        ax1.grid(True, color='white', alpha=0.1)
        
        # Gráfico 2: Descenso del Gradiente
        ax2.set_facecolor('#1e293b')
        ax2.plot(historial_iteraciones, historial_costos, color='#ef4444', linewidth=2, alpha=0.6, label='Curva de Costo J')
        ax2.scatter(iteracion, costo_actual, color='#ff0055', s=150, edgecolors='white', linewidths=2, label='Punto Óptimo', zorder=5)
        ax2.set_xlabel("Iteraciones", color='white')
        ax2.set_ylabel("Costo / Margen de Error", color='white')
        ax2.tick_params(colors='white')
        ax2.set_title("Optimización por Derivadas", color='white', fontsize=12, fontweight='bold')
        ax2.legend(facecolor='#0f172a', edgecolor='white', labelcolor='white')
        ax2.grid(True, color='white', alpha=0.1)
        
        grafico_placeholder.pyplot(fig)
        plt.close(fig)
        
        # 6. Éxito de Convergencia
        if ha_convergido:
            alertas_placeholder.success(f"🎉 **¡CONVERGENCIA EXITOSA!** El motor alcanzó el punto mínimo global aplicando el límite de tolerancia.")
            alertas_placeholder.info(f"**Ecuación Final Optimizada:** $Y = {w:.4f} X + {b:.4f}$")
            break
            
        # 7. Regla de actualización
        w -= alpha * dw
        b -= alpha * db
        error_anterior = costo_actual
        
        if velocidad > 0:
            time.sleep(velocidad)