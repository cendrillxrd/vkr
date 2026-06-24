import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from io import BytesIO
import base64
from typing import Dict, Any, List, Optional


class EDAService:
    def __init__(self):
        plt.switch_backend('Agg')
        # Установка стиля
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")

        # Настройка матплотлиб для лучшего качества
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['savefig.dpi'] = 100
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12

    def _figure_to_base64(self, fig) -> str:
        """Конвертация matplotlib фигуры в base64 строку"""
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return img_base64

    def create_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                            hue_col: str = None, title: str = None,
                            trendline: bool = False) -> str:
        """Создание scatter plot с опцией trendline"""
        fig, ax = plt.subplots(figsize=(10, 6))

        if hue_col and hue_col in df.columns:
            scatter = sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col,
                                      alpha=0.6, ax=ax)
        else:
            scatter = sns.scatterplot(data=df, x=x_col, y=y_col, alpha=0.6, ax=ax)

        if trendline:
            # Добавляем линию тренда
            sns.regplot(data=df, x=x_col, y=y_col, scatter=False,
                        ax=ax, color='red', line_kws={"linestyle": "--"})

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Точечный график: {x_col} vs {y_col}')

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)

        return self._figure_to_base64(fig)

    def create_boxplot(self, df: pd.DataFrame, column: str, group_by: str = None,
                       title: str = None) -> str:
        """Создание boxplot"""
        fig, ax = plt.subplots(figsize=(10, 6))

        if group_by and group_by in df.columns:
            sns.boxplot(data=df, x=group_by, y=column, ax=ax, palette='Set3')
            plt.xticks(rotation=45, ha='right')
        else:
            sns.boxplot(data=df, y=column, ax=ax, palette='Set3')

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Ящик с усами: {column}')

        return self._figure_to_base64(fig)

    def create_histogram(self, df: pd.DataFrame, column: str, bins: int = 30,
                         kde: bool = True, title: str = None) -> str:
        """Создание гистограммы"""
        fig, ax = plt.subplots(figsize=(10, 6))

        sns.histplot(data=df, x=column, bins=bins, kde=kde, ax=ax,
                     color='skyblue', edgecolor='black', alpha=0.7)

        if kde:
            # Добавляем отдельную линию KDE для лучшей видимости
            ax2 = ax.twinx()
            sns.kdeplot(data=df, x=column, ax=ax2, color='red', linewidth=2)
            ax2.set_ylabel('Плотность')

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Гистрограмма: {column}')

        ax.set_xlabel(column)
        ax.set_ylabel('Частота')

        return self._figure_to_base64(fig)

    def create_correlation_heatmap(self, df: pd.DataFrame, title: str = None) -> str:
        """Создание тепловой карты корреляции"""
        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.empty:
            return ""

        # Удаляем колонки с константными значениями
        valid_cols = numeric_df.columns[numeric_df.nunique() > 1]
        if len(valid_cols) < 2:
            return ""

        numeric_df = numeric_df[valid_cols]

        fig, ax = plt.subplots(figsize=(12, 10))
        corr_matrix = numeric_df.corr()

        # Маска для верхнего треугольника
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        # Тепловая карта
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm',
                    center=0, square=True, linewidths=.5, ax=ax,
                    fmt='.2f', annot_kws={'size': 8},
                    cbar_kws={"shrink": .8})

        if title:
            ax.set_title(title, fontsize=16, pad=20)
        else:
            ax.set_title('Матрица корреляций', fontsize=16, pad=20)

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        return self._figure_to_base64(fig)

    def create_pairplot(self, df: pd.DataFrame, columns: List[str],
                        hue_col: str = None) -> str:
        """Создание pairplot"""
        if len(columns) > 5:
            columns = columns[:5]

        # Подготавливаем данные
        plot_data = df[columns + ([hue_col] if hue_col and hue_col in df.columns else [])]
        plot_data = plot_data.dropna()

        if len(plot_data) == 0:
            return ""

        # Создаем pairplot
        g = sns.pairplot(plot_data, hue=hue_col if hue_col in plot_data.columns else None,
                         diag_kind='kde', corner=True,
                         plot_kws={'alpha': 0.6, 's': 50})

        g.fig.suptitle('Парные отношения', y=1.02, fontsize=16)

        buf = BytesIO()
        g.fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close('all')

        return img_base64

    def create_distribution_plots(self, df: pd.DataFrame, column: str) -> str:
        """Создание комплексных графиков распределения"""
        data = df[column].dropna()

        if len(data) == 0:
            return ""

        fig = plt.figure(figsize=(14, 10))

        # Grid для графиков
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        # Гистограмма с KDE
        ax1 = fig.add_subplot(gs[0, 0])
        sns.histplot(data=data, kde=True, ax=ax1, color='skyblue', edgecolor='black')
        ax1.set_title('Распределение с KDE')
        ax1.set_xlabel(column)

        # Box plot
        ax2 = fig.add_subplot(gs[0, 1])
        sns.boxplot(y=data, ax=ax2, color='lightgreen')
        ax2.set_title('Ящик с усами')

        # Violin plot
        ax3 = fig.add_subplot(gs[0, 2])
        sns.violinplot(y=data, ax=ax3, color='lightcoral')
        ax3.set_title('Скрипичный график')

        # Q-Q plot
        ax4 = fig.add_subplot(gs[1, 0])
        from scipy import stats
        stats.probplot(data, dist="norm", plot=ax4)
        ax4.set_title('Q-Q График')

        # ECDF plot
        ax5 = fig.add_subplot(gs[1, 1])
        sns.ecdfplot(data=data, ax=ax5)
        ax5.set_title('ECDF')
        ax5.set_xlabel(column)

        # Strip plot
        ax6 = fig.add_subplot(gs[1, 2])
        sns.stripplot(y=data, ax=ax6, color='orange', alpha=0.5, jitter=True)
        ax6.set_title('Полосный график')

        fig.suptitle(f'Анализ распределения: {column}', fontsize=16, y=1.02)

        return self._figure_to_base64(fig)

    def create_violin_plot(self, df: pd.DataFrame, column: str,
                           group_by: str = None, title: str = None) -> str:
        """Создание violin plot"""
        fig, ax = plt.subplots(figsize=(10, 6))

        if group_by and group_by in df.columns:
            sns.violinplot(data=df, x=group_by, y=column, ax=ax, palette='Set3')
            plt.xticks(rotation=45, ha='right')
        else:
            sns.violinplot(data=df, y=column, ax=ax, palette='Set3')

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Скрипичный график: {column}')

        return self._figure_to_base64(fig)

    def create_bar_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                        title: str = None, horizontal: bool = False) -> str:
        """Создание bar plot"""
        fig, ax = plt.subplots(figsize=(10, 6))

        # Агрегируем данные если нужно
        plot_data = df.groupby(x_col)[y_col].mean().reset_index()

        if horizontal:
            sns.barplot(data=plot_data, y=x_col, x=y_col, ax=ax, palette='viridis')
        else:
            sns.barplot(data=plot_data, x=x_col, y=y_col, ax=ax, palette='viridis')
            plt.xticks(rotation=45, ha='right')

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Столбчатая диаграмма: {x_col} vs {y_col}')

        return self._figure_to_base64(fig)

    def create_line_plot(self, df: pd.DataFrame, x_col: str, y_col: str,
                         title: str = None) -> str:
        """Создание линейного графика"""
        fig, ax = plt.subplots(figsize=(12, 6))

        # Сортируем по x для правильного отображения линии
        plot_data = df.sort_values(by=x_col)

        ax.plot(plot_data[x_col], plot_data[y_col], linewidth=2, marker='o',
                markersize=4, alpha=0.7)

        if title:
            ax.set_title(title)
        else:
            ax.set_title(f'Линейный график: {x_col} vs {y_col}')

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.grid(True, alpha=0.3)

        if plot_data[x_col].dtype == 'object':
            plt.xticks(rotation=45, ha='right')

        return self._figure_to_base64(fig)

    def create_missing_values_plot(self, df: pd.DataFrame) -> str:
        """Визуализация пропущенных значений"""
        # Подготавливаем данные о пропусках
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        if missing.empty:
            # Нет пропусков
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.text(0.5, 0.5, 'Не найдено пропущенных значений',
                    ha='center', va='center', fontsize=16, fontweight='bold')
            ax.set_axis_off()
            return self._figure_to_base64(fig)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Bar plot пропусков
        ax1 = axes[0]
        colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(missing)))
        bars = ax1.barh(range(len(missing)), missing.values, color=colors)
        ax1.set_yticks(range(len(missing)))
        ax1.set_yticklabels(missing.index)
        ax1.set_xlabel('Количество пропущенных значений')
        ax1.set_title('Пропущенные значения в колонках')
        ax1.invert_yaxis()

        # Добавляем значения на бары
        for i, (bar, val) in enumerate(zip(bars, missing.values)):
            ax1.text(val + max(missing.values) * 0.02, bar.get_y() + bar.get_height() / 2,
                     f'{val} ({val / len(df) * 100:.1f}%)', va='center')

        # Тепловая карта пропусков
        ax2 = axes[1]
        # Создаем матрицу пропусков для визуализации
        missing_matrix = df[missing.index].isnull()

        sns.heatmap(missing_matrix, cmap=['#f0f0f0', '#d62728'],
                    cbar=False, yticklabels=False, ax=ax2)
        ax2.set_title('Пропущенные значения')
        ax2.set_xlabel('Колонки')
        ax2.set_ylabel('Строки')

        plt.tight_layout()
        return self._figure_to_base64(fig)