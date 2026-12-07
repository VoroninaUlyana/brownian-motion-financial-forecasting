"""
Прогнозирование S&P 500 по моделям ABM, GBM и fBM:
- Оценки параметров μ и σ
- Проверка гипотез адекватности: критерий Шапиро — Уилка, тест Льюнга — Бокса, ARCH-тест Энгла, ADF-тест
- Прогноз на заданный шаг, вероятности движения вверх/вниз на величину Δ за время Δt,
  пошаговые приращения по заданной вероятности P (вверх и вниз)
- Сравнение моделей на тестовой выборке (MAE, RMSE) и экспорт в Excel

Запуск:
    py app.py
"""

from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import yfinance as yf

from scipy.stats import norm, shapiro
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_absolute_error, mean_squared_error

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


APP_TITLE = "S&P 500 — прогнозирование по ABM, GBM и fBM"


def download_prices(ticker: str, start: str, end: str) -> pd.Series:
    data = yf.download(
        ticker, start=start, end=end, auto_adjust=True,
        progress=False, threads=False
    )
    if data.empty:
        raise ValueError("Данные не загружены. Проверьте тикер, даты и подключение к интернету.")

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" not in data.columns.get_level_values(0):
            raise ValueError("В загруженных данных отсутствует столбец Close.")
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        if "Close" not in data.columns:
            raise ValueError("В загруженных данных отсутствует столбец Close.")
        close = data["Close"]

    close = pd.to_numeric(close, errors="coerce").dropna()
    close.name = ticker
    if len(close) < 100:
        raise ValueError("Слишком мало наблюдений для анализа (нужно не менее 100).")
    return close


def hurst_second_difference(series: pd.Series):
    returns = np.asarray(series, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) < 8:
        raise ValueError("Недостаточно данных для оценки показателя Херста.")
    x = np.r_[0.0, np.cumsum(returns)]

    def sum_squared_second_diff(step):
        d2 = x[2 * step:] - 2.0 * x[step:-step] + x[:-2 * step]
        return float(np.sum(d2 ** 2))

    s2 = sum_squared_second_diff(1)
    s4 = sum_squared_second_diff(2)
    if s2 <= 0 or s4 <= 0:
        raise ValueError("Невозможно оценить показатель Херста: нулевая дисперсия.")
    h = 0.5 * np.log2(s4 / s2)
    if not 0 < h < 1:
        raise ValueError(
            f"Оценка H={h:.4f} вне (0, 1). Выберите другой период анализа; "
            "оценка не ограничивается искусственно."
        )
    sigma = np.sqrt(s2 / ((len(x) - 2) * (4 - 2 ** (2 * h))))
    return float(h), float(sigma), np.array([s2, s4])


def fbm_gamma(lag, H):
    lag = np.asarray(lag, dtype=float)
    return 0.5 * (
        np.abs(lag + 1) ** (2 * H)
        - 2 * np.abs(lag) ** (2 * H)
        + np.abs(lag - 1) ** (2 * H)
    )


def fbm_conditional_sum(history, H, sigma, mu, horizon, max_history=250):
    hist = np.asarray(history, dtype=float)[-max_history:]
    n = len(hist)
    if n < 10:
        return float(mu * horizon), float(sigma * np.sqrt(horizon))

    idx = np.arange(n)
    K = fbm_gamma(np.abs(idx[:, None] - idx[None, :]), H)
    K += np.eye(n) * 1e-8

    future = np.arange(horizon)
    cross_lags = n + future[:, None] - idx[None, :]
    cross = fbm_gamma(cross_lags, H)
    Kf = fbm_gamma(np.abs(future[:, None] - future[None, :]), H)

    residuals = hist - mu
    conditional_mean_vector = cross @ np.linalg.solve(K, residuals)
    conditional_cov = Kf - cross @ np.linalg.solve(K, cross.T)
    conditional_cov = (conditional_cov + conditional_cov.T) / 2

    ones = np.ones(horizon)
    total_mean = mu * horizon + conditional_mean_vector.sum()
    total_var = (sigma ** 2) * float(ones @ conditional_cov @ ones)
    return float(total_mean), float(np.sqrt(max(total_var, 1e-14)))


def calculate_statistics(series: pd.Series, alpha: float = 0.05):
    x = pd.Series(series).dropna().astype(float)
    sample = x.sample(min(len(x), 5000), random_state=42) if len(x) else x

    if len(sample) >= 3:
        shapiro_stat, shapiro_p = shapiro(sample)
    else:
        shapiro_stat, shapiro_p = np.nan, np.nan

    try:
        lb_lags = [lag for lag in (10, 20) if lag < len(x)]
        lb = acorr_ljungbox(x, lags=lb_lags, return_df=True)
        lb10_stat = float(lb["lb_stat"].iloc[0]) if len(lb) >= 1 else np.nan
        lb10_p = float(lb["lb_pvalue"].iloc[0]) if len(lb) >= 1 else np.nan
        lb20_stat = float(lb["lb_stat"].iloc[-1]) if len(lb) >= 2 else np.nan
        lb20_p = float(lb["lb_pvalue"].iloc[-1]) if len(lb) >= 2 else np.nan
    except Exception:
        lb10_stat, lb10_p, lb20_stat, lb20_p = np.nan, np.nan, np.nan, np.nan

    try:
        if len(x) > 20:
            arch_res = het_arch(x)
            arch_stat, arch_p = float(arch_res[0]), float(arch_res[1])
        else:
            arch_stat, arch_p = np.nan, np.nan
    except Exception:
        arch_stat, arch_p = np.nan, np.nan

    try:
        if len(x) > 20:
            adf_res = adfuller(x)
            adf_stat, adf_p = float(adf_res[0]), float(adf_res[1])
        else:
            adf_stat, adf_p = np.nan, np.nan
    except Exception:
        adf_stat, adf_p = np.nan, np.nan

    def verdict_gt(p, ok_txt, fail_txt):
        if pd.isna(p):
            return "Н/Д"
        return (
            f"Гипотеза не отклонена ({ok_txt}, p={p:.4g} > {alpha})"
            if p > alpha
            else f"Гипотеза отклонена ({fail_txt}, p={p:.4g} ≤ {alpha})"
        )

    def verdict_lt(p, ok_txt, fail_txt):
        if pd.isna(p):
            return "Н/Д"

        return (
            f"Нулевая гипотеза о единичном корне отклонена: "
            f"{ok_txt} (p={p:.4g} < {alpha})"
            if p < alpha
            else
            f"Нулевая гипотеза о единичном корне не отклонена: "
            f"{fail_txt} (p={p:.4g} ≥ {alpha})"
        )

    return {
        "Количество наблюдений": len(x),
        "Шапиро — Уилка (статистика W)": float(shapiro_stat),
        "Шапиро — Уилка (p-value)": float(shapiro_p),
        "Вывод (Шапиро — Уилка)": verdict_gt(shapiro_p, "нормальное распределение", "отклонение от нормальности"),
        "Льюнга — Бокса, лаг 10 (статистика Q)": lb10_stat,
        "Льюнга — Бокса, лаг 10 (p-value)": lb10_p,
        "Вывод (Льюнга — Бокса, лаг 10)": verdict_gt(lb10_p, "нет автокорреляции", "есть автокорреляция"),
        "Льюнга — Бокса, лаг 20 (статистика Q)": lb20_stat,
        "Льюнга — Бокса, лаг 20 (p-value)": lb20_p,
        "Вывод (Льюнга — Бокса, лаг 20)": verdict_gt(lb20_p, "нет автокорреляции", "есть автокорреляция"),
        "ARCH-тест Энгла (статистика LM)": arch_stat,
        "ARCH-тест Энгла (p-value)": arch_p,
        "Вывод (ARCH-тест Энгла)": verdict_gt(arch_p, "нет ARCH-эффекта", "есть ARCH-эффект"),
        "ADF-тест Дики — Фуллера (статистика)": adf_stat,
        "ADF-тест Дики — Фуллера (p-value)": adf_p,
        "Вывод (ADF-тест)": verdict_lt(adf_p, "ряд стационарен", "ряд нестационарен"),
    }

def fbm_standardized_innovations(series, H, mu, sigma, max_obs=500):
    """
    Стандартизованные инновации fBM с сохранением исходных дат.
    """
    if isinstance(series, pd.Series):
        x_series = series.dropna().astype(float).iloc[-max_obs:]
        index = x_series.index
        x = x_series.to_numpy(dtype=float)
    else:
        x = np.asarray(series, dtype=float)[-max_obs:]
        index = pd.RangeIndex(len(x))

    n = len(x)

    if n < 20:
        raise ValueError("Недостаточно наблюдений для диагностики fBM.")

    if sigma <= 0:
        raise ValueError("Волатильность fBM должна быть положительной.")

    indices = np.arange(n)

    covariance = fbm_gamma(
        np.abs(indices[:, None] - indices[None, :]),
        H
    )

    covariance += np.eye(n) * 1e-8

    L = np.linalg.cholesky(covariance)

    residuals = (x - mu) / sigma
    innovations = np.linalg.solve(L, residuals)

    return pd.Series(innovations, index=index)


class BrownianApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1380x900")
        self.root.minsize(1100, 740)

        self.prices = None
        self.train_prices = None
        self.test_prices = None
        self.train_increments = None
        self.train_returns = None
        self.params = {}
        self.comparison_table = None

        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Тикер:").pack(side="left")
        self.ticker_var = tk.StringVar(value="^GSPC")
        ttk.Entry(top, textvariable=self.ticker_var, width=10).pack(side="left", padx=(4, 10))

        ttk.Label(top, text="Начало:").pack(side="left")
        self.start_var = tk.StringVar(value="2025-01-01")
        ttk.Entry(top, textvariable=self.start_var, width=11).pack(side="left", padx=(4, 10))

        ttk.Label(top, text="Конец:").pack(side="left")
        self.end_var = tk.StringVar(value="2026-01-01")
        ttk.Entry(top, textvariable=self.end_var, width=11).pack(side="left", padx=(4, 10))

        ttk.Label(top, text="Обучение (%):").pack(side="left")
        self.train_var = tk.StringVar(value="80")
        ttk.Entry(top, textvariable=self.train_var, width=5).pack(side="left", padx=(4, 10))

        ttk.Button(top, text="1. Загрузить и оценить модели", command=self.load_data).pack(side="left", padx=4)
        ttk.Button(top, text="Сохранить полный Excel", command=self.save_excel).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Задан индекс S&P 500 (^GSPC). Нажмите «1. Загрузить и оценить модели».")
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=5).pack(side="bottom", fill="x")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.tab_data = ttk.Frame(self.notebook)
        self.tab_changes = ttk.Frame(self.notebook)
        self.tab_tests = ttk.Frame(self.notebook)
        self.tab_diploma = ttk.Frame(self.notebook)
        self.tab_all_report = ttk.Frame(self.notebook)
        self.tab_compare = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_data, text="1. Данные (Время / Значение)")
        self.notebook.add(self.tab_changes, text="2. Анализ приращений")
        self.notebook.add(self.tab_tests, text="3. Параметры и тесты")
        self.notebook.add(self.tab_diploma, text="4. Прогноз, вероятности и приращения")
        self.notebook.add(self.tab_all_report, text="5. Вывод по всем 3 моделям")
        self.notebook.add(self.tab_compare, text="6. Ошибки на тесте (MAE / RMSE)")

        self._build_data_tab()
        self._build_changes_tab()
        self._build_tests_tab()
        self._build_diploma_tab()
        self._build_all_report_tab()
        self._build_compare_tab()

    def _tree(self, parent, columns, headings, height=10):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, padx=8, pady=4)
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        ybar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        xbar = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        for col, heading in zip(columns, headings):
            tree.heading(col, text=heading)
            tree.column(col, width=110, anchor="center")
        tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    def _make_plot_area(self, parent):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, padx=8, pady=6)
        fig = Figure(figsize=(8, 4.2), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill="x")
        return fig, ax, canvas

    def _build_data_tab(self):
        pane = ttk.Panedwindow(self.tab_data, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=1)
        pane.add(right, weight=2)
        ttk.Label(left, text="Значения индекса по времени", font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=8, pady=5)
        self.data_tree = self._tree(left, ("step", "date", "price"), ("Время", "Дата", "Значение"), 18)
        self.fig_price, self.ax_price, self.canvas_price = self._make_plot_area(right)

    def _build_changes_tab(self):
        pane = ttk.Panedwindow(self.tab_changes, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=1)
        pane.add(right, weight=2)

        controls = ttk.Frame(left)
        controls.pack(fill="x", padx=8, pady=8)
        ttk.Label(controls, text="Модель:").pack(anchor="w")
        self.change_model_var = tk.StringVar(value="ABM")
        cb = ttk.Combobox(
            controls, textvariable=self.change_model_var, state="readonly",
            values=["ABM", "GBM", "fBM"]
        )
        cb.pack(fill="x", pady=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.update_changes())
        ttk.Button(controls, text="Показать приращения", command=self.update_changes).pack(fill="x")

        self.adequacy_label = ttk.Label(left, text="", font=("Segoe UI", 9, "bold"), wraplength=340)
        self.adequacy_label.pack(anchor="w", padx=8, pady=4)

        self.change_tree = self._tree(left, ("step", "date", "norm_val"), ("Время", "Дата", "Норм. приращение ΔY"), 16)
        self.fig_change, self.ax_change, self.canvas_change = self._make_plot_area(right)

    def _build_tests_tab(self):
        top = ttk.Frame(self.tab_tests, padding=8)
        top.pack(fill="x")

        ttk.Label(
        top,
        text="Выберите модель:",
        font=("Segoe UI", 10, "bold")
        ).pack(side="left")

        self.test_model_var = tk.StringVar(value="ABM")

        test_cb = ttk.Combobox(
        top,
        textvariable=self.test_model_var,
        state="readonly",
        width=10,
        values=["ABM", "GBM", "fBM"]
        )
        test_cb.pack(side="left", padx=8)
        test_cb.bind(
        "<<ComboboxSelected>>",
        lambda event: self.show_model_tests()
        )

        self.test_model_info = ttk.Label(
        self.tab_tests,
        text="Сначала загрузите данные и оцените модели.",
        font=("Segoe UI", 9, "bold"),
        wraplength=1100
        )
        self.test_model_info.pack(anchor="w", padx=12, pady=5)

        self.tests_tree = self._tree(
        self.tab_tests,
        ("indicator", "value"),
        ("Показатель", "Значение / результат"),
        22
        )
        self.tests_tree.column("indicator", width=400)
        self.tests_tree.column("value", width=750)

    def _build_diploma_tab(self):
        bar = ttk.Frame(self.tab_diploma, padding=(8, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="Модель:", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.active_model_var = tk.StringVar(value="ABM")
        cb = ttk.Combobox(bar, textvariable=self.active_model_var, state="readonly", width=10, values=["ABM", "GBM", "fBM"])
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.on_model_changed())

        self.model_params_banner = ttk.Label(bar, text="")
        self.model_params_banner.pack(side="left", padx=12)

        pane = ttk.Panedwindow(self.tab_diploma, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=1)
        pane.add(right, weight=2)

        # 1. Прогноз на заданный шаг
        f1 = ttk.LabelFrame(left, text="1. Прогноз цены через заданное время", padding=6)
        f1.pack(fill="x", padx=8, pady=3)
        row_a = ttk.Frame(f1)
        row_a.pack(fill="x")
        ttk.Label(row_a, text="Шаг прогноза:").pack(side="left")
        self.step_h_var = tk.StringVar(value="8")
        ttk.Entry(row_a, textvariable=self.step_h_var, width=7).pack(side="left", padx=6)
        ttk.Button(row_a, text="Построить прогноз", command=self.run_step_forecast).pack(side="left", padx=4)
        self.step_res_lbl = ttk.Label(f1, text="Прогноз: —", wraplength=390)
        self.step_res_lbl.pack(anchor="w", pady=(4, 0))

        # 2. Вероятность увеличения / уменьшения на величину Δ за время Δt
        f2 = ttk.LabelFrame(left, text="2. Вероятность изменения цены на Δ (пунктов) за время Δt", padding=6)
        f2.pack(fill="x", padx=8, pady=3)
        r_b1 = ttk.Frame(f2)
        r_b1.pack(fill="x", pady=1)
        ttk.Label(r_b1, text="Требуемое приращение цены Δ (пункты):").pack(side="left")
        self.delta_pts_var = tk.StringVar(value="10")
        ttk.Entry(r_b1, textvariable=self.delta_pts_var, width=8).pack(side="left", padx=6)

        r_b2 = ttk.Frame(f2)
        r_b2.pack(fill="x", pady=1)
        ttk.Label(r_b2, text="Промежуток времени Δt (шагов):").pack(side="left")
        self.dt_prob_var = tk.StringVar(value="13")
        ttk.Entry(r_b2, textvariable=self.dt_prob_var, width=8).pack(side="left", padx=6)

        r_b3 = ttk.Frame(f2)
        r_b3.pack(fill="x", pady=3)
        ttk.Button(r_b3, text="Вероятность увеличения цены", command=lambda: self.run_prob_delta("up")).pack(side="left", padx=(0, 4))
        ttk.Button(r_b3, text="Вероятность уменьшения цены", command=lambda: self.run_prob_delta("down")).pack(side="left")

        self.prob_res_lbl = ttk.Label(f2, text="P = —", font=("Segoe UI", 9, "bold"), wraplength=390)
        self.prob_res_lbl.pack(anchor="w", pady=(2, 0))

        # 3. Квантили накопленного изменения при заданной вероятности P.
        f3 = ttk.LabelFrame(left, text="3. Квантили накопленного изменения при P", padding=6)
        f3.pack(fill="both", expand=True, padx=8, pady=3)
        r_c1 = ttk.Frame(f3)
        r_c1.pack(fill="x", pady=1)
        ttk.Label(r_c1, text="Вероятность P:").pack(side="left")
        self.target_p_var = tk.StringVar(value="0.7")
        ttk.Entry(r_c1, textvariable=self.target_p_var, width=6).pack(side="left", padx=4)
        ttk.Label(r_c1, text="(горизонты строятся автоматически)").pack(side="left", padx=6)

        r_c2 = ttk.Frame(f3)
        r_c2.pack(fill="x", pady=3)
        ttk.Button(r_c2, text="Движение цены вверх", command=lambda: self.run_inc_by_prob("up")).pack(side="left", padx=(0, 4))
        ttk.Button(r_c2, text="Движение цены вниз", command=lambda: self.run_inc_by_prob("down")).pack(side="left")

        self.inc_p_res_lbl = ttk.Label(f3, text="Приращения: —", wraplength=390)
        self.inc_p_res_lbl.pack(anchor="w", pady=(2, 2))

        self.prob_steps_tree = self._tree(
            f3,
            ("i", "t", "inc", "price", "pos"),
            ("Горизонт i", "t", "Накопл. изменение", "Квантиль цены", "Направление"),
            8
        )
        self.prob_steps_tree.column("i", width=55)
        self.prob_steps_tree.column("t", width=55)
        self.prob_steps_tree.column("inc", width=95)
        self.prob_steps_tree.column("price", width=95)
        self.prob_steps_tree.column("pos", width=65)

        self.fig_dip, self.ax_dip, self.canvas_dip = self._make_plot_area(right)

    def _build_all_report_tab(self):
        ctrl = ttk.Frame(self.tab_all_report, padding=8)
        ctrl.pack(fill="x")
        ttk.Button(
            ctrl,
            text="Обновить вывод по всем 3 моделям (ABM, GBM, fBM)",
            command=self.generate_all_three_report
        ).pack(side="left")

        self.all_report_text = tk.Text(self.tab_all_report, wrap="word", font=("Consolas", 10), padx=10, pady=10)
        ybar = ttk.Scrollbar(self.tab_all_report, orient="vertical", command=self.all_report_text.yview)
        self.all_report_text.configure(yscrollcommand=ybar.set)
        ybar.pack(side="right", fill="y")
        self.all_report_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def _build_compare_tab(self):
        ctrl = ttk.Frame(self.tab_compare, padding=8)
        ctrl.pack(fill="x")
        ttk.Button(ctrl, text="Рассчитать ошибки на тестовой выборке", command=self.compare_models).pack(side="left")
        ttk.Label(
            ctrl,
            text="  (Одношаговый сдвиг мал по сравнению с дневным размахом, поэтому кривые на 1 шаге близки)"
        ).pack(side="left")
        self.compare_tree = self._tree(self.tab_compare, ("model", "mae", "rmse"), ("Модель", "MAE", "RMSE"), 4)
        self.fig_compare, self.ax_compare, self.canvas_compare = self._make_plot_area(self.tab_compare)

    def _clear_tree(self, tree):
        for item in tree.get_children():
            tree.delete(item)

    def _fill_tree(self, tree, rows):
        self._clear_tree(tree)
        for row in rows:
            tree.insert("", "end", values=row)

    def load_data(self):
        try:
            start = self.start_var.get().strip()
            end = self.end_var.get().strip()
            datetime.strptime(start, "%Y-%m-%d")
            datetime.strptime(end, "%Y-%m-%d")
            if start >= end:
                raise ValueError("Дата начала должна быть раньше даты окончания.")
            ticker = self.ticker_var.get().strip()
            if not ticker:
                raise ValueError("Введите тикер.")

            self.status_var.set("Загружаются данные…")
            self.root.update_idletasks()
            self.prices = download_prices(ticker, start, end)

            self._fill_tree(self.data_tree, [
                (i + 1, d.strftime("%Y-%m-%d"), f"{v:.3f}")
                for i, (d, v) in enumerate(self.prices.items())
            ])

            steps = np.arange(1, len(self.prices) + 1)
            self.ax_price.clear()
            self.ax_price.plot(steps, self.prices.values, color="black", linewidth=1.1, label="Цена индекса")
            self.ax_price.set_title(f"Динамика {ticker}")
            self.ax_price.set_xlabel("Время")
            self.ax_price.set_ylabel("Значение")
            self.ax_price.grid(True, linestyle="--", alpha=0.4)
            self.ax_price.legend()
            self.fig_price.tight_layout()
            self.canvas_price.draw()

            self.analyze()
            self.update_changes()
            self.on_model_changed()
            self.generate_all_three_report()
            self.status_var.set(f"Загружено {len(self.prices)} наблюдений ({ticker}).")
        except Exception as exc:
            self.status_var.set("Ошибка загрузки.")
            messagebox.showerror("Ошибка", str(exc))

    def analyze(self):
        if self.prices is None:
            return

        try:
            share: float = float(self.train_var.get()) / 100

            if not 0.5 <= share <= 0.95:
                raise ValueError("Доля обучения должна быть от 50 до 95%.")

            split = int(len(self.prices) * share)

            self.train_prices = self.prices.iloc[:split]
            self.test_prices = self.prices.iloc[split:]

            if len(self.test_prices) < 2:
                raise ValueError("Тестовая выборка слишком мала.")

            self.train_increments = self.train_prices.diff().dropna()
            self.train_returns = np.log(
                self.train_prices / self.train_prices.shift(1)
            ).dropna()

            # ABM
            mu_a = float(self.train_increments.mean())
            sig_a = float(self.train_increments.std(ddof=0))

            norm_a = (
                self.train_increments - mu_a
            ) / max(sig_a, 1e-12)

            # GBM
            m_g = float(self.train_returns.mean())
            sig_g = float(self.train_returns.std(ddof=0))
            mu_g = m_g + sig_g**2 / 2

            norm_g = (
                self.train_returns - m_g
            ) / max(sig_g, 1e-12)

            # fBM
            H, sig_f, second_difference_sums = hurst_second_difference(self.train_returns)

            fbm_increments = self.train_returns.copy()

            norm_f_increments = (
                fbm_increments - m_g
            ) / max(sig_f, 1e-12)

            norm_f = fbm_standardized_innovations(
                fbm_increments,
                H,
                m_g,
                sig_f
            )

            fbm_inc_stats = calculate_statistics(fbm_increments)

            fbm_norm_inc_stats = calculate_statistics(norm_f_increments)

            stats_a = calculate_statistics(norm_a)
            stats_g = calculate_statistics(norm_g)
            stats_f = calculate_statistics(norm_f)

            self.params = {
                "ABM": {
                    "mu": mu_a,
                    "sigma": sig_a,
                    "norm_series": norm_a
                },
                "GBM": {
                    "m": m_g,
                    "mu": mu_g,
                    "sigma": sig_g,
                    "norm_series": norm_g
                },
                "fBM": {
    "mu": m_g,
    "m": m_g,
    "sigma": sig_f,
    "H": H,

    "norm_series": norm_f_increments,

    "innovations": norm_f,

    "increments": fbm_increments,
    "increment_stats": fbm_inc_stats,
    "normalized_increment_stats": fbm_norm_inc_stats,
    "innovation_stats": stats_f,

    "second_difference_sums": second_difference_sums
},
                "last_price": float(self.train_prices.iloc[-1]),
                "last_step": len(self.train_prices),
                "inc_stats": calculate_statistics(self.train_increments),
                "return_stats": calculate_statistics(self.train_returns)
            }

            self.model_diagnostics = {
                "ABM": {
                    "stats": stats_a,
                    "parameters": [
                        ("Среднее приращение μ", mu_a),
                        ("Волатильность σ", sig_a),
                        ("Тип анализируемого ряда", "Стандартизированные приращения цены")
                    ]
                },
                "GBM": {
                    "stats": stats_g,
                    "parameters": [
                        ("Логарифмический снос m", m_g),
                        ("Снос μ = m + σ²/2", mu_g),
                        ("Волатильность σ", sig_g),
                        ("Тип анализируемого ряда", "Стандартизированные лог-доходности")
                    ]
                },
                "fBM": {
                    "stats": stats_f,
                    "increment_stats": fbm_inc_stats,
                    "parameters": [
                        ("Логарифмический снос m", m_g),
                        ("Волатильность σ", sig_f),
                        ("Показатель Херста H", H),
                        ("Тип анализируемого ряда", "Стандартизированные инновации fBM")
                    ]
                }
            }

            self.show_model_tests()

            self.status_var.set(
                f"Анализ завершён. Обучение: {len(self.train_prices)}, "
                f"тест: {len(self.test_prices)}. H={H:.4f}."
            )

        except Exception as exc:
            messagebox.showerror("Ошибка анализа", str(exc))

    def show_model_tests(self):
        if not hasattr(self, "model_diagnostics"):
            return

        model = self.test_model_var.get()
        data = self.model_diagnostics[model]

        rows = []

        for name, value in data["parameters"]:
            if isinstance(value, (float, np.floating)):
                rows.append((name, f"{value:.8f}"))
            else:
                rows.append((name, value))

        rows.append((" ", " "))

        if model == "fBM":
            rows.append(("СТАТИСТИКА ИСХОДНЫХ ПРИРАЩЕНИЙ fBM", ""))

            for name, value in data["increment_stats"].items():
                if isinstance(value, (float, np.floating)):
                    rows.append((name, f"{value:.6g}"))
                else:
                    rows.append((name, str(value)))

            rows.append((" ", " "))
            rows.append(("ТЕСТЫ СТАНДАРТИЗОВАННЫХ ИННОВАЦИЙ fBM", ""))

        else:
            rows.append(("СТАТИСТИЧЕСКИЕ ТЕСТЫ", ""))

        rows.append(("Количество наблюдений", data["stats"]["Количество наблюдений"]))

        for name, value in data["stats"].items():
            if name == "Количество наблюдений":
                continue

            if isinstance(value, (float, np.floating)):
                rows.append((name, f"{value:.6g}"))
            else:
                rows.append((name, str(value)))

        self._fill_tree(self.tests_tree, rows)

        self.test_model_info.config(
            text=f"Модель {model}: параметры и результаты статистических тестов"
        )

    def update_changes(self):
        if not self.params:
            return

        m = self.change_model_var.get()

        norm_s = self.params[m]["norm_series"]

        if m == "ABM":
            stats = self.params["inc_stats"]
        elif m == "GBM":
            stats = self.params["return_stats"]
        else:
            stats = self.params["fBM"]["normalized_increment_stats"]

        self._fill_tree(self.change_tree, [
            (
                i + 1,
                d.strftime("%Y-%m-%d"),
                f"{v:.6f}"
            )
            for i, (d, v) in enumerate(norm_s.items())
        ])

        self.adequacy_label.config(
            text=(
                f"{m}: Шапиро-Уилк p={stats['Шапиро — Уилка (p-value)']:.4g}, "
                f"Льюнг-Бокс(10) p={stats['Льюнга — Бокса, лаг 10 (p-value)']:.4g}, "
                f"ARCH p={stats['ARCH-тест Энгла (p-value)']:.4g}, "
                f"ADF p={stats['ADF-тест Дики — Фуллера (p-value)']:.4g}"
            )
        )

        steps = np.arange(1, len(norm_s) + 1)

        self.ax_change.clear()
        self.ax_change.plot(
            steps,
            norm_s.values,
            color="black",
            linewidth=0.85
        )
        self.ax_change.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=0.8
        )

        self.ax_change.set_title(
            f"Стандартизованные приращения ΔY(t) — модель {m}"
        )
        self.ax_change.set_xlabel("Время")
        self.ax_change.set_ylabel("Стандартизованное приращение")
        self.ax_change.grid(True, linestyle="--", alpha=0.4)

        self.fig_change.tight_layout()
        self.canvas_change.draw()

    def on_model_changed(self):
        if not self.params:
            return
        m = self.active_model_var.get()
        if m == "ABM":
            txt = f"Оценка среднего μ = {self.params['ABM']['mu']:.5f} | Оценка волатильности σ = {self.params['ABM']['sigma']:.5f}"
        elif m == "GBM":
            txt = f"Лог-снос m = {self.params['GBM']['m']:.6f} | Снос μ = {self.params['GBM']['mu']:.6f} | Волатильность σ = {self.params['GBM']['sigma']:.6f}"
        else:
            txt = f"Показатель Херста H = {self.params['fBM']['H']:.4f} | Лог-снос m = {self.params['fBM']['mu']:.6f} | Волатильность σ = {self.params['fBM']['sigma']:.6f}"
        self.model_params_banner.config(text=txt)
        self._plot_forecast(None, None, title=f"Цена индекса ({m})")

    def _plot_forecast(self, fut_x, fut_y, title: str, label_red: str = "Прогноз"):
        t0 = self.params["last_step"]
        window = min(150, t0)
        hist_x = np.arange(t0 - window + 1, t0 + 1)
        hist_y = self.train_prices.iloc[t0 - window:t0].to_numpy(dtype=float)

        self.ax_dip.clear()
        self.ax_dip.plot(hist_x, hist_y, color="black", linewidth=1.1, label="Цена индекса")
        if fut_x is not None and fut_y is not None and len(fut_x) > 0:
            self.ax_dip.plot(fut_x, fut_y, color="red", linewidth=1.5, label=label_red)
        self.ax_dip.set_title(title)
        self.ax_dip.set_xlabel("Время")
        self.ax_dip.set_ylabel("Значение")
        self.ax_dip.grid(True, linestyle="--", alpha=0.4)
        self.ax_dip.legend()
        self.fig_dip.tight_layout()
        self.canvas_dip.draw()

    def _calc_single_step_forecast(self, model: str, h: int) -> float:
        p0 = self.params["last_price"]
        if model == "ABM":
            return float(p0 + self.params["ABM"]["mu"] * h)
        if model == "GBM":
            return float(p0 * np.exp(self.params["GBM"]["mu"] * h))
        H = self.params["fBM"]["H"]
        sig = self.params["fBM"]["sigma"]
        mu = self.params["fBM"]["mu"]
        tot_m, tot_sd = fbm_conditional_sum(self.train_returns.to_numpy(dtype=float), H, sig, mu, h)
        return float(p0 * np.exp(tot_m + 0.5 * (tot_sd ** 2)))

    def run_step_forecast(self):
        if not self.params:
            return
        try:
            m = self.active_model_var.get()
            h = int(self.step_h_var.get())
            if h < 1:
                raise ValueError("Шаг прогноза должен быть >= 1.")
            p0 = self.params["last_price"]
            t0 = self.params["last_step"]
            p_hat = self._calc_single_step_forecast(m, h)

            self.step_res_lbl.config(text=f"[{m}] Прогноз на шаг {h} (t={t0 + h}): {p_hat:.3f}")
            self._plot_forecast([t0, t0 + h], [p0, p_hat], title=f"[{m}] Прогноз на шаг {h}")
        except Exception as exc:
            messagebox.showerror("Ошибка прогноза", str(exc))

    def _calc_prob_delta(self, model: str, delta_pts: float, dt: int, direction: str):
        p0 = self.params["last_price"]
        if model == "ABM":
            mu, sig = self.params["ABM"]["mu"], self.params["ABM"]["sigma"]
            sd = sig * np.sqrt(dt)
            if direction == "up":
                prob = 1.0 - norm.cdf((delta_pts - mu * dt) / max(sd, 1e-12))
                return float(prob), float(p0 + delta_pts)
            prob = norm.cdf((-delta_pts - mu * dt) / max(sd, 1e-12))
            return float(prob), float(p0 - delta_pts)

        if direction == "up":
            target_price = p0 + delta_pts
            log_delta = np.log(target_price / p0)
        else:
            if p0 - delta_pts <= 0:
                raise ValueError("Приращение вниз превышает текущую цену.")
            target_price = p0 - delta_pts
            log_delta = np.log(p0 / target_price)

        if model == "GBM":
            m_g, sig_g = self.params["GBM"]["m"], self.params["GBM"]["sigma"]
            sd = sig_g * np.sqrt(dt)
            prob = (1.0 - norm.cdf((log_delta - m_g * dt) / max(sd, 1e-12))) if direction == "up" else norm.cdf((-log_delta - m_g * dt) / max(sd, 1e-12))
            return float(prob), float(target_price)

        H = self.params["fBM"]["H"]
        sig_f = self.params["fBM"]["sigma"]
        mu_f = self.params["fBM"]["mu"]
        tot_m, tot_sd = fbm_conditional_sum(self.train_returns.to_numpy(dtype=float), H, sig_f, mu_f, dt)
        prob = (1.0 - norm.cdf((log_delta - tot_m) / max(tot_sd, 1e-12))) if direction == "up" else norm.cdf((-log_delta - tot_m) / max(tot_sd, 1e-12))
        return float(prob), float(target_price)

    def _plot_probability_distribution(self, model: str, dt: int,
                                       direction: str, target_price: float,
                                       probability: float):
        """График распределения будущей цены и вероятностного хвоста."""
        p0 = self.params["last_price"]
        if model == "ABM":
            mu = self.params["ABM"]["mu"] * dt
            sd = max(self.params["ABM"]["sigma"] * np.sqrt(dt), 1e-12)
            mean_price = p0 + mu
            lo = min(p0 - 4 * sd, target_price) - 0.02 * p0
            hi = max(p0 + 4 * sd, target_price) + 0.02 * p0
            x = np.linspace(max(1e-6, lo), hi, 600)
            density = norm.pdf(x, loc=mean_price, scale=sd)
            tail = x >= target_price if direction == "up" else x <= target_price
        else:
            if model == "GBM":
                mean_log = self.params["GBM"]["m"] * dt
                sd_log = max(self.params["GBM"]["sigma"] * np.sqrt(dt), 1e-12)
            else:
                mean_log, sd_log = fbm_conditional_sum(
                    self.train_returns.to_numpy(dtype=float),
                    self.params["fBM"]["H"], self.params["fBM"]["sigma"],
                    self.params["fBM"]["mu"], dt
                )
                sd_log = max(sd_log, 1e-12)
            mean_price = p0 * np.exp(mean_log + 0.5 * sd_log ** 2)
            q_lo = p0 * np.exp(mean_log - 4 * sd_log)
            q_hi = p0 * np.exp(mean_log + 4 * sd_log)
            lo = min(q_lo, target_price) * 0.98
            hi = max(q_hi, target_price) * 1.02
            x = np.linspace(max(1e-6, lo), hi, 600)
            z = (np.log(x / p0) - mean_log) / sd_log
            density = norm.pdf(z) / (x * sd_log)
            tail = x >= target_price if direction == "up" else x <= target_price

        self.ax_dip.clear()
        self.ax_dip.plot(x, density, color="navy", linewidth=1.6,
                         label="Плотность будущей цены")
        self.ax_dip.fill_between(x, 0, density, where=tail,
                                 color="tomato", alpha=0.35,
                                 label=f"Вероятностный хвост P={probability:.4f}")
        self.ax_dip.axvline(target_price, color="red", linestyle="--",
                            linewidth=1.3, label=f"Целевой уровень {target_price:.2f}")
        self.ax_dip.axvline(mean_price, color="green", linestyle=":",
                            linewidth=1.3, label=f"E[S] = {mean_price:.2f}")
        self.ax_dip.set_title(
            f"{model}: распределение цены через {dt} торговых дней "
            f"({ 'рост' if direction == 'up' else 'снижение' })"
        )
        self.ax_dip.set_xlabel("Будущая цена индекса S&P 500")
        self.ax_dip.set_ylabel("Плотность вероятности")
        self.ax_dip.grid(True, linestyle="--", alpha=0.35)
        self.ax_dip.legend()
        self.fig_dip.tight_layout()
        self.canvas_dip.draw()

    def _plot_probability_time_series(self, model: str, dt: int,
                                      direction: str, delta_pts: float,
                                      target_price: float, probability: float):
        """Временная иллюстрация события изменения цены на Delta за dt."""
        p0 = self.params["last_price"]
        t0 = self.params["last_step"]
        horizons = np.arange(0, dt + 1)
        forecast = []
        for h in horizons:
            if model == "ABM":
                value = p0 + self.params["ABM"]["mu"] * h
            elif model == "GBM":
                value = p0 * np.exp(self.params["GBM"]["mu"] * h)
            else:
                if h == 0:
                    total_mean = 0.0
                    total_sd = 0.0
                else:
                    total_mean, total_sd = fbm_conditional_sum(
                        self.train_returns.to_numpy(dtype=float),
                        self.params["fBM"]["H"], self.params["fBM"]["sigma"],
                        self.params["fBM"]["mu"], h
                    )
                value = p0 * np.exp(total_mean + 0.5 * total_sd ** 2)
            forecast.append(value)

        window = min(150, len(self.train_prices))
        hist_x = np.arange(t0 - window + 1, t0 + 1)
        hist_y = self.train_prices.iloc[-window:].to_numpy(dtype=float)
        fut_x = t0 + horizons

        self.ax_dip.clear()
        self.ax_dip.plot(hist_x, hist_y, color="black", linewidth=1.1,
                         label="Фактическая цена")
        self.ax_dip.plot(fut_x, forecast, color="navy", linewidth=1.6,
                         marker="o", markersize=3, label="Точечный прогноз")
        self.ax_dip.axhline(target_price, color="red", linestyle="--",
                            linewidth=1.3,
                            label=f"Целевой уровень {target_price:.2f}")
        self.ax_dip.scatter([t0 + dt], [target_price], color="red", zorder=5)
        self.ax_dip.axvline(t0 + dt, color="gray", linestyle=":", linewidth=1)
        self.ax_dip.set_title(
            f"{model}: вероятность изменения цены на {delta_pts:.2f} "
            f"за {dt} торговых дней: P={probability:.4f}"
        )
        self.ax_dip.set_xlabel("Время, торговые дни")
        self.ax_dip.set_ylabel("Значение индекса S&P 500")
        self.ax_dip.grid(True, linestyle="--", alpha=0.35)
        self.ax_dip.legend()
        self.fig_dip.tight_layout()
        self.canvas_dip.draw()

    def run_prob_delta(self, direction: str):
        if not self.params:
            return
        try:
            m = self.active_model_var.get()
            delta_pts = float(self.delta_pts_var.get())
            dt = int(self.dt_prob_var.get())
            if delta_pts <= 0 or dt < 1:
                raise ValueError("Δ должно быть > 0, а Δt >= 1.")

            p0 = self.params["last_price"]
            t0 = self.params["last_step"]
            prob, target_price = self._calc_prob_delta(m, delta_pts, dt, direction)
            word = "увеличения" if direction == "up" else "уменьшения"

            self.prob_res_lbl.config(
                text=f"[{m}] Вероятность {word} на {delta_pts:.2f} п. (до {target_price:.2f}) за {dt} ш.: P = {prob:.4f}"
            )
            self._plot_probability_time_series(
                m, dt, direction, delta_pts, target_price, prob
            )
        except Exception as exc:
            messagebox.showerror("Ошибка расчёта вероятности", str(exc))

    def _calc_trajectory_by_prob(self, model: str, prob: float,
                             max_steps: int, direction: str):
       
        if not 0 < prob < 1:
            raise ValueError("Вероятность должна быть между 0 и 1.")

        if max_steps < 1:
            raise ValueError("Количество шагов должно быть положительным.")

        if direction not in ("up", "down"):
            raise ValueError("Неизвестное направление движения.")

        p0 = self.params["last_price"]
        t0 = self.params["last_step"]

        z = norm.ppf(1.0 - prob) if direction == "up" else norm.ppf(prob)

        ret_hist = self.train_returns.to_numpy(dtype=float)

        matched_xs = []
        matched_ys = []
        first_step = None
        all_rows = []

        for i in range(1, max_steps + 1):
            if model == "ABM":
                mu = self.params["ABM"]["mu"]
                sig = self.params["ABM"]["sigma"]

                inc_pts = mu * i + z * sig * np.sqrt(i)
                price = p0 + inc_pts

            elif model == "GBM":
                m = self.params["GBM"]["m"]
                sig = self.params["GBM"]["sigma"]

                log_return = m * i + z * sig * np.sqrt(i)

                price = p0 * np.exp(log_return)
                inc_pts = price - p0

            else:
                H = self.params["fBM"]["H"]
                sig = self.params["fBM"]["sigma"]
                mu = self.params["fBM"]["mu"]

                total_mean, total_sd = fbm_conditional_sum(
                    ret_hist, H, sig, mu, i
                )

                log_return = total_mean + z * total_sd

                price = p0 * np.exp(log_return)
                inc_pts = price - p0

            matches_direction = (
                inc_pts > 0 if direction == "up" else inc_pts < 0
            )

            if matches_direction:
                if first_step is None:
                    first_step = t0 + i

                matched_xs.append(t0 + i)
                matched_ys.append(float(price))

            all_rows.append((
                i,
                t0 + i,
                float(inc_pts),
                float(price),
                "Да" if matches_direction else "Нет"
            ))

        return matched_xs, matched_ys, first_step, all_rows

    def _probability_horizon(self):
        if self.test_prices is not None and len(self.test_prices) > 0:
            return max(1, min(60, len(self.test_prices)))
        return 60


    def compare_models(self):
        if not self.params or self.train_prices is None or self.test_prices is None:
            return

        try:
            previous_prices = np.concatenate([
                [float(self.train_prices.iloc[-1])],
                self.test_prices.iloc[:-1].to_numpy(dtype=float)
            ])

            actual = self.test_prices.to_numpy(dtype=float)

            mu_a = self.params["ABM"]["mu"]
            mu_g = self.params["GBM"]["mu"]

            # ABM
            pred_a = previous_prices + mu_a

            # GBM
            pred_g = previous_prices * np.exp(mu_g)

            # fBM: для каждой прогнозируемой даты используем
            # только доходности, известные на момент прогноза.
            all_returns = np.log(
                self.prices / self.prices.shift(1)
            ).dropna()

            test_dates = self.test_prices.index

            H = self.params["fBM"]["H"]
            sigma = self.params["fBM"]["sigma"]
            mu = self.params["fBM"]["mu"]

            pred_f = []

            for j in range(len(self.test_prices)):
                if j == 0:
                    origin_date = self.train_prices.index[-1]
                else:
                    origin_date = test_dates[j - 1]

                known = (
                    all_returns.loc[all_returns.index <= origin_date]
                    .tail(250)
                    .to_numpy(dtype=float)
                )

                total_mean, total_sd = fbm_conditional_sum(
                    known, H, sigma, mu, 1
                )

                forecast = previous_prices[j] * np.exp(
                    total_mean + 0.5 * total_sd ** 2
                )

                pred_f.append(forecast)

            pred_f = np.asarray(pred_f)

            rows = []

            for name, pred in [
                ("ABM", pred_a),
                ("GBM", pred_g),
                ("fBM", pred_f)
            ]:
                mae = mean_absolute_error(actual, pred)
                rmse = np.sqrt(mean_squared_error(actual, pred))

                rows.append((name, mae, rmse))

            self.comparison_table = pd.DataFrame(
                rows,
                columns=["Модель", "MAE", "RMSE"]
            )

            self._fill_tree(
                self.compare_tree,
                [
                    (name, f"{mae:.4f}", f"{rmse:.4f}")
                    for name, mae, rmse in rows
                ]
            )

            self.ax_compare.clear()

            x_idx = np.arange(len(self.test_prices))

            self.ax_compare.plot(
                x_idx,
                actual,
                color="black",
                label="Фактические значения",
                linewidth=1.2
            )

            self.ax_compare.plot(
                x_idx, pred_a, color="tab:orange", linestyle="--",
                linewidth=1.8, label="ABM", alpha=0.95, zorder=3
            )
            self.ax_compare.plot(
                x_idx, pred_g, color="tab:blue", linestyle="-",
                linewidth=1.5, label="GBM", alpha=0.9, zorder=2
            )
            self.ax_compare.plot(
                x_idx, pred_f, color="tab:purple", linestyle="-.",
                linewidth=1.5, label="fBM", alpha=0.9, zorder=2
            )

            self.ax_compare.set_title(
                "Сравнение моделей на тестовой выборке"
            )
            self.ax_compare.set_xlabel("Шаг тестовой выборки")
            self.ax_compare.set_ylabel("Значение индекса")
            self.ax_compare.grid(True, linestyle="--", alpha=0.4)
            self.ax_compare.legend()

            self.fig_compare.tight_layout()
            self.canvas_compare.draw()

        except Exception as exc:
            messagebox.showerror(
                "Ошибка сравнения",
                str(exc)
            )

    def save_excel(self):
        if self.prices is None or not self.params:
            messagebox.showwarning("Нет результатов", "Сначала загрузите данные.")
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить результаты",
            defaultextension=".xlsx",
            initialfile="SP500_ABM_GBM_fBM_курсовая.xlsx",
            filetypes=[("Excel", "*.xlsx")]
        )
        if not path:
            return
        try:
            raw = pd.DataFrame({
                "Время": np.arange(1, len(self.prices) + 1),
                "Цена": self.prices.values,
                "Обычное приращение": self.prices.diff().values,
                "Логарифмическая доходность": np.log(self.prices / self.prices.shift(1)).values,
            }, index=self.prices.index)

            h = int(self.step_h_var.get())
            delta_pts = float(self.delta_pts_var.get())
            dt = int(self.dt_prob_var.get())
            prob = float(self.target_p_var.get())
            max_steps = self._probability_horizon()

            summary_rows = []
            step_tables = []

            for m in ("ABM", "GBM", "fBM"):
                p_hat = self._calc_single_step_forecast(m, h)
                p_up, _ = self._calc_prob_delta(m, delta_pts, dt, "up")
                p_dn, _ = self._calc_prob_delta(m, delta_pts, dt, "down")
                _, _, step_up, rows_up = self._calc_trajectory_by_prob(m, prob, max_steps, "up")
                _, _, step_dn, rows_dn = self._calc_trajectory_by_prob(m, prob, max_steps, "down")

                summary_rows.append({
                    "Модель": m,
                    "Начальная цена": self.params["last_price"],
                    f"Прогноз на шаг {h}": p_hat,
                    f"P(увеличение на {delta_pts} за {dt})": p_up,
                    f"P(уменьшение на {delta_pts} за {dt})": p_dn,
                    f"Первый горизонт с положительной квантилью (P={prob})": step_up if step_up else "Нет",
                    f"Первый горизонт с отрицательной квантилью (P={prob})": step_dn if step_dn else "Нет",
                    f"Квантиль накопленного изменения на горизонте {max_steps} (вверх)": rows_up[-1][2],
                    f"Квантиль накопленного изменения на горизонте {max_steps} (вниз)": rows_dn[-1][2],
                })

                df_up = pd.DataFrame(rows_up, columns=["Шаг i", "t", "Приращение вверх", "Цена вверх", "Положительное"])
                df_dn = pd.DataFrame(rows_dn, columns=["Шаг i", "t", "Приращение вниз", "Цена вниз", "Положительное"])
                df_m = pd.merge(df_up, df_dn, on=["Шаг i", "t"], suffixes=(" (вверх)", " (вниз)"))
                df_m.insert(0, "Модель", m)
                step_tables.append(df_m)

            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                raw.to_excel(writer, sheet_name="Исходные данные")
                pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Прогнозы и вероятности", index=False)
                pd.concat(step_tables, ignore_index=True).to_excel(writer, sheet_name=f"Пошагово при P={prob}", index=False)
                pd.DataFrame(list(self.params["inc_stats"].items()), columns=["Показатель", "Значение"]).to_excel(
                    writer, sheet_name="Тесты ABM", index=False
                )
                pd.DataFrame(list(self.params["return_stats"].items()), columns=["Показатель", "Значение"]).to_excel(
                    writer, sheet_name="Тесты GBM и fBM", index=False
                )
                for model in ("ABM", "GBM", "fBM"):
                    diagnostic = self.model_diagnostics[model]

                    parameter_rows = [
                        {"Показатель": name, "Значение": value}
                        for name, value in diagnostic["parameters"]
                    ]

                    test_rows = [
                        {"Показатель": name, "Значение": value}
                        for name, value in diagnostic["stats"].items()
                    ]

                    pd.DataFrame(parameter_rows).to_excel(
                        writer,
                        sheet_name=f"Параметры {model}",
                        index=False
                    )

                    pd.DataFrame(test_rows).to_excel(
                        writer,
                        sheet_name=f"Тесты {model}",
                        index=False
                    )
                pd.DataFrame(
                    list(self.params["fBM"]["increment_stats"].items()),
                    columns=["Показатель", "Значение"]
                ).to_excel(
                    writer,
                    sheet_name="Приращения fBM",
                    index=False
                )

                pd.DataFrame(
                    list(self.params["fBM"]["normalized_increment_stats"].items()),
                    columns=["Показатель", "Значение"]
                ).to_excel(
                    writer,
                    sheet_name="Норм. приращения fBM",
                    index=False
                )

                pd.DataFrame(
                    list(self.params["fBM"]["innovation_stats"].items()),
                    columns=["Показатель", "Значение"]
                ).to_excel(
                    writer,
                    sheet_name="Инновации fBM",
                    index=False
                )
                if self.comparison_table is not None:
                    self.comparison_table.to_excel(writer, sheet_name="Ошибки теста", index=False)
            messagebox.showinfo("Сохранение", f"Файл сохранён:\n{path}")
        except Exception as exc:
            messagebox.showerror("Ошибка сохранения", str(exc))


    def run_inc_by_prob(self, direction: str):
        if not self.params:
            return

        try:
            prob = float(self.target_p_var.get())
            max_steps = self._probability_horizon()

            if not 0 < prob < 1:
                raise ValueError(
                    "Вероятность P должна быть между 0 и 1."
                )

            if max_steps < 1:
                raise ValueError(
                    "Количество шагов должно быть положительным."
                )

            m = self.active_model_var.get()

            _, _, first_step, all_rows = self._calc_trajectory_by_prob(
                m, prob, max_steps, direction
            )

            display_rows = [
                (i, t, f"{inc:.3f}", f"{price:.3f}", sign)
                for i, t, inc, price, sign in all_rows
            ]

            self._fill_tree(self.prob_steps_tree, display_rows)

            word = "вверх" if direction == "up" else "вниз"

            steps = [row[0] for row in all_rows]
            prices = [row[3] for row in all_rows]

            self.ax_dip.clear()

            window = min(150, len(self.train_prices))
            hist_x = np.arange(self.params["last_step"] - window + 1,
                               self.params["last_step"] + 1)
            hist_y = self.train_prices.iloc[-window:].to_numpy(dtype=float)
            self.ax_dip.plot(
                hist_x,
                hist_y,
                color="black",
                linewidth=1.1,
                label="Фактическая цена"
            )

            self.ax_dip.plot(
                [self.params["last_step"]] + [row[1] for row in all_rows],
                [self.params["last_price"]] + prices,
                color="red",
                linewidth=1.5,
                marker="o",
                markersize=3,
                label=f"Квантиль цены при P={prob:.2f}"
            )

            if first_step is not None:
                self.ax_dip.axvline(
                    first_step,
                    color="green",
                    linestyle=":",
                    linewidth=1.2,
                    label=f"Первое приращение в направлении {word}"
                )

            self.ax_dip.set_title(
                f"{m}: временной прогноз цены при P={prob:.2f} "
                f"(движение {word})"
            )

            self.ax_dip.set_xlabel("Горизонт прогноза i (торговые дни)")
            self.ax_dip.set_ylabel("Значение индекса S&P 500")
            self.ax_dip.grid(True, linestyle="--", alpha=0.4)
            self.ax_dip.legend()

            self.fig_dip.tight_layout()
            self.canvas_dip.draw()

            if first_step is not None:
                first_i = first_step - self.params["last_step"]
                result = (
                    f"Первая квантиль накопленного изменения со знаком «{word}» "
                    f"получена на горизонте {first_i}."
                )
            else:
                result = (
                    f"На заданном диапазоне горизонтов квантиль со знаком «{word}» "
                    f"не получена."
                )

            self.inc_p_res_lbl.config(
                text=f"[{m}] P={prob:.2f}. {result}"
            )

            self.status_var.set(
                f"{m}: расчёт завершён. Направление: {word}. {result}"
            )

        except ValueError as exc:
            messagebox.showerror("Ошибка ввода", str(exc))

        except Exception as exc:
            messagebox.showerror(
                "Ошибка расчёта",
                f"Не удалось рассчитать приращения:\n{exc}"
            )

    def generate_all_three_report(self):
        if not self.params:
            return

        try:
            h = int(self.step_h_var.get())
            delta_pts = float(self.delta_pts_var.get())
            dt = int(self.dt_prob_var.get())
            prob = float(self.target_p_var.get())
            max_steps = self._probability_horizon()

            if h < 1 or dt < 1:
                raise ValueError("Все временные интервалы должны быть положительными.")

            if delta_pts <= 0:
                raise ValueError("Величина Δ должна быть положительной.")

            if not 0 < prob < 1:
                raise ValueError("Вероятность P должна быть между 0 и 1.")

            p0 = self.params["last_price"]
            t0 = self.params["last_step"]

            lines = [
                f"АНАЛИЗ МОДЕЛЕЙ ABM, GBM И fBM ДЛЯ {self.ticker_var.get().strip()}",
                "",
                "1. ИСХОДНЫЕ ДАННЫЕ",
                f"Последнее значение обучающей выборки: {p0:.3f}",
                f"Время последнего наблюдения: t={t0}",
                f"Количество наблюдений для обучения: {len(self.train_prices)}",
                f"Количество наблюдений для тестирования: {len(self.test_prices)}",
                "",
                "Исходный график индекса общий для всех трёх моделей.",
                "Остальные расчёты выполняются отдельно для каждой модели.",
                "=" * 90
            ]

            for m in ("ABM", "GBM", "fBM"):

                p_hat = self._calc_single_step_forecast(m, h)

                p_up, target_up = self._calc_prob_delta(
                    m, delta_pts, dt, "up"
                )

                p_dn, target_dn = self._calc_prob_delta(
                    m, delta_pts, dt, "down"
                )

                _, _, step_up, rows_up = self._calc_trajectory_by_prob(
                    m, prob, max_steps, "up"
                )

                _, _, step_dn, rows_dn = self._calc_trajectory_by_prob(
                    m, prob, max_steps, "down"
                )

                if m == "ABM":
                    parameters = self.params["ABM"]
                    stats = self.model_diagnostics["ABM"]["stats"]

                    parameter_text = (
                        f"μ = {parameters['mu']:.8f}; "
                        f"σ = {parameters['sigma']:.8f}"
                    )

                elif m == "GBM":
                    parameters = self.params["GBM"]
                    stats = self.model_diagnostics["GBM"]["stats"]

                    parameter_text = (
                        f"m = {parameters['m']:.8f}; "
                        f"μ = {parameters['mu']:.8f}; "
                        f"σ = {parameters['sigma']:.8f}"
                    )

                else:
                    parameters = self.params["fBM"]
                    stats = self.model_diagnostics["fBM"]["stats"]

                    parameter_text = (
                        f"H = {parameters['H']:.6f}; "
                        f"m = {parameters['mu']:.8f}; "
                        f"σ = {parameters['sigma']:.8f}"
                    )

                lines.extend([
                    "",
                    "=" * 90,
                    f"МОДЕЛЬ {m}",
                    "=" * 90,

                    "2. ДИАГНОСТИКА ПРЕДПОСЫЛОК И ОЦЕНКА ПАРАМЕТРОВ",
                    f"Оценённые параметры: {parameter_text}",
                    f"Шапиро — Уилка: p-value = {stats['Шапиро — Уилка (p-value)']:.6g}",
                    f"Льюнг — Бокс (лаг 10): p-value = {stats['Льюнга — Бокса, лаг 10 (p-value)']:.6g}",
                    f"ARCH-тест Энгла: p-value = {stats['ARCH-тест Энгла (p-value)']:.6g}",
                    f"ADF-тест: p-value = {stats['ADF-тест Дики — Фуллера (p-value)']:.6g}",

                    "",
                    "3. ПРОГНОЗ ЦЕНЫ",
                    f"Прогноз на {h} шагов: {p_hat:.3f}",

                    "",
                    "4. ИЛЛЮСТРАЦИЯ ПРОГНОЗА",
                    "График строится во вкладке «Прогноз, вероятности и приращения».",

                    "",
                    "5. ВЕРОЯТНОСТЬ УВЕЛИЧЕНИЯ ЦЕНЫ НА Δ",
                    f"Δ = {delta_pts:.3f}; Δt = {dt}",
                    f"Целевой уровень цены: {target_up:.3f}",
                    f"Вероятность увеличения не менее чем на Δ: {p_up:.6f}",

                    "",
                    "6. ИЛЛЮСТРАЦИЯ ДВИЖЕНИЯ ВВЕРХ",
                    "График строится при нажатии «Вероятность увеличения цены».",

                    "",
                    "7. ВЕРОЯТНОСТЬ УМЕНЬШЕНИЯ ЦЕНЫ НА Δ",
                    f"Целевой уровень цены: {target_dn:.3f}",
                    f"Вероятность уменьшения не менее чем на Δ: {p_dn:.6f}",

                    "",
                    "8. ИЛЛЮСТРАЦИЯ ДВИЖЕНИЯ ВНИЗ",
                    "График строится при нажатии «Вероятность уменьшения цены».",

                    "",
                    "9. ПРИРАЩЕНИЯ ПО ЗАДАННОЙ ВЕРОЯТНОСТИ P",
                    f"P = {prob:.3f}; диапазон горизонтов i=1,...,{max_steps}",
                    f"Приращение вверх на последнем шаге: {rows_up[-1][2]:.3f}",
                    f"Приращение вниз на последнем шаге: {rows_dn[-1][2]:.3f}",

                    "",
                    "10. АНАЛИЗ ЗНАКОВЫХ ПРИРАЩЕНИЙ",
"",
"Движение вверх:",
(
    f"Первое положительное приращение: шаг {step_up - t0}"
    if step_up is not None
    else "Положительные приращения на заданном горизонте отсутствуют."
),
f"Приращение на последнем шаге: {rows_up[-1][2]:.3f}",
f"Количество положительных приращений: "
f"{sum(row[2] > 0 for row in rows_up)}",
"",
"Движение вниз:",
(
    f"Первое отрицательное приращение: шаг {step_dn - t0}"
    if step_dn is not None
    else "Отрицательные приращения на заданном горизонте отсутствуют."
),
f"Приращение на последнем шаге: {rows_dn[-1][2]:.3f}",
f"Количество отрицательных приращений: "
f"{sum(row[2] < 0 for row in rows_dn)}",
"",
"Приращения представлены со знаком: положительные значения "
"соответствуют росту, отрицательные — снижению цены.",
"Иллюстрация приращений отображается на графике с нулевой линией.",

                    "",
                    "Примечание: результаты статистических тестов являются "
                    "диагностическими характеристиками, а не доказательством "
                    "истинности выбранной модели."
                ])

            self.all_report_text.delete("1.0", tk.END)
            self.all_report_text.insert("1.0", "\n".join(lines))

        except Exception as exc:
            messagebox.showerror("Ошибка вывода", str(exc))



def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    BrownianApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
