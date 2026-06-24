"""
Генератор тестового датасета для приложения регрессионного анализа.
Тема: Анализ данных о продажах на маркетплейсе.
Содержит пропуски, выбросы, категориальные данные.
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

n_samples = 3000

print("Генерация датасета о продажах на маркетплейсе...")

# ========== ЧИСЛОВЫЕ ПРИЗНАКИ ==========

# Цена товара (руб)
base_price = np.random.lognormal(mean=8, sigma=1.2, size=n_samples)
base_price = np.round(base_price, -1)  # округляем до десятков
base_price = np.clip(base_price, 100, 150000)

# Себестоимость (примерно 40-70% от цены)
cost_ratio = np.random.uniform(0.4, 0.7, n_samples)
cost = np.round(base_price * cost_ratio, -1)

# Количество проданных единиц (целевая переменная)
# Зависит от цены, рейтинга, доставки, скидки
sales_base = 500

# Влияние цены (дороже → меньше продаж)
price_effect = -base_price / 200

# Влияние рейтинга
rating = np.random.normal(4.3, 0.6, n_samples)
rating = np.clip(rating, 1, 5)
rating = np.round(rating, 1)
rating_effect = (rating - 3) * 80

# Влияние скидки
discount = np.random.choice([0, 5, 10, 15, 20, 25, 30, 40, 50], n_samples,
                            p=[0.15, 0.05, 0.10, 0.12, 0.18, 0.15, 0.12, 0.08, 0.05])
discount_effect = discount * 15

# Влияние времени доставки
delivery_days = np.random.choice([1, 2, 3, 5, 7, 10, 14], n_samples,
                                 p=[0.10, 0.25, 0.30, 0.15, 0.10, 0.07, 0.03])
delivery_effect = -delivery_days * 25

# Влияние количества отзывов
reviews_count = np.random.exponential(50, n_samples).astype(int)
reviews_count = np.clip(reviews_count, 0, 500)
reviews_effect = np.log1p(reviews_count) * 30

# Влияние позиции в поиске
search_position = np.random.randint(1, 101, n_samples)
position_effect = -search_position * 2

# Сезонный фактор
months = np.random.randint(1, 13, n_samples)
season_effect = np.where((months >= 11) | (months <= 1), 150, 0)  # ноя-янв повышенный спрос
season_effect += np.where((months >= 5) & (months <= 8), 50, 0)   # май-авг умеренный

# Шум
noise = np.random.normal(0, 100, n_samples)

# Итоговое количество продаж
sales = (sales_base + price_effect + rating_effect + discount_effect +
         delivery_effect + reviews_effect + position_effect + season_effect + noise)
sales = np.round(sales).astype(int)
sales = np.clip(sales, 5, 3000)

# Выручка
revenue = np.round(sales * base_price, -2)

# Прибыль
profit = np.round(revenue - (sales * cost), -2)

# ========== КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ ==========

# Категория товара
categories = ['Электроника', 'Одежда', 'Товары для дома', 'Косметика',
              'Спорттовары', 'Книги', 'Продукты', 'Зоотовары', 'Автотовары', 'Игрушки']
category = np.random.choice(categories, n_samples,
                           p=[0.18, 0.16, 0.14, 0.12, 0.10, 0.08, 0.08, 0.06, 0.05, 0.03])

# Подкатегория
subcategories = {
    'Электроника': ['Смартфоны', 'Ноутбуки', 'Наушники', 'Планшеты', 'Аксессуары'],
    'Одежда': ['Футболки', 'Джинсы', 'Куртки', 'Платья', 'Обувь'],
    'Товары для дома': ['Посуда', 'Текстиль', 'Освещение', 'Декор', 'Мебель'],
    'Косметика': ['Уход за лицом', 'Макияж', 'Парфюмерия', 'Уход за волосами'],
    'Спорттовары': ['Фитнес', 'Йога', 'Бег', 'Плавание', 'Велоспорт'],
    'Книги': ['Художественные', 'Бизнес', 'Учебники', 'Комиксы'],
    'Продукты': ['Чай', 'Кофе', 'Сладости', 'Специи'],
    'Зоотовары': ['Корма', 'Игрушки', 'Уход', 'Аксессуары'],
    'Автотовары': ['Аксессуары', 'Уход', 'Электроника', 'Инструменты'],
    'Игрушки': ['Конструкторы', 'Куклы', 'Настольные игры', 'Мягкие игрушки']
}

subcategory = []
for cat in category:
    subcategory.append(np.random.choice(subcategories[cat]))
subcategory = np.array(subcategory)

# Бренд
brand_tiers = ['Premium', 'Средний', 'Бюджетный', 'Новый бренд', 'Собственная марка']
brand = np.random.choice(brand_tiers, n_samples, p=[0.12, 0.33, 0.30, 0.15, 0.10])

# Продавец
seller_types = ['Официальный дилер', 'Маркетплейс', 'Частный продавец', 'ИП']
seller = np.random.choice(seller_types, n_samples, p=[0.25, 0.45, 0.20, 0.10])

# Регион доставки
regions = ['Москва', 'Санкт-Петербург', 'Центральный ФО', 'Приволжский ФО',
           'Южный ФО', 'Уральский ФО', 'Сибирский ФО', 'Дальневосточный ФО']
region = np.random.choice(regions, n_samples,
                         p=[0.30, 0.15, 0.12, 0.12, 0.10, 0.08, 0.08, 0.05])

# Способ доставки
delivery_type = np.random.choice(
    ['Курьер', 'Пункт выдачи', 'Почта России', 'Самовывоз'],
    n_samples, p=[0.40, 0.45, 0.10, 0.05]
)

# Наличие на складе
stock_status = np.random.choice(['В наличии', 'Под заказ', 'Мало осталось'],
                               n_samples, p=[0.65, 0.20, 0.15])

# ========== СОЗДАЕМ DATAFRAME ==========

df = pd.DataFrame({
    # Числовые признаки
    'price': base_price,
    'cost': cost,
    'rating': rating,
    'discount': discount,
    'delivery_days': delivery_days,
    'reviews_count': reviews_count,
    'search_position': search_position,
    'month': months,

    # Категориальные признаки
    'category': category,
    'subcategory': subcategory,
    'brand': brand,
    'seller': seller,
    'region': region,
    'delivery_type': delivery_type,
    'stock_status': stock_status,

    # Целевые переменные и метрики
    'sales': sales,
    'revenue': revenue,
    'profit': profit
})

print(f"Создано {len(df)} записей")

# ========== ДОБАВЛЯЕМ ПРОПУСКИ ==========

missing_config = {
    'price': 0.02,           # 2%
    'cost': 0.05,            # 5%
    'rating': 0.04,          # 4%
    'discount': 0.03,        # 3%
    'delivery_days': 0.03,   # 3%
    'reviews_count': 0.06,   # 6%
    'search_position': 0.04, # 4%
    'brand': 0.04,           # 4%
    'seller': 0.02,          # 2%
    'region': 0.03,          # 3%
    'delivery_type': 0.03,   # 3%
    'stock_status': 0.05,    # 5%
}

print("\nДобавление пропусков:")
for col, rate in missing_config.items():
    mask = np.random.random(n_samples) < rate
    df.loc[mask, col] = np.nan
    print(f"  {col}: {mask.sum()} пропусков ({rate*100:.0f}%)")

# ========== ДОБАВЛЯЕМ ВЫБРОСЫ ==========

print("\nДобавление выбросов:")

# Выбросы цены (аномально дорогие товары)
outlier_idx = np.random.choice(n_samples, 20, replace=False)
df.loc[outlier_idx, 'price'] = np.random.uniform(200000, 500000, 20)
print(f"  Аномально высокая цена: 20 товаров")

# Выбросы продаж (подозрительно много)
outlier_idx = np.random.choice(n_samples, 15, replace=False)
df.loc[outlier_idx, 'sales'] = np.random.randint(3000, 10000, 15)
print(f"  Аномально высокие продажи: 15 товаров")

# Выбросы по рейтингу
outlier_idx = np.random.choice(n_samples, 10, replace=False)
df.loc[outlier_idx, 'rating'] = np.random.uniform(0.5, 1.5, 10)
print(f"  Аномально низкий рейтинг: 10 товаров")

# Выбросы по отзывам
outlier_idx = np.random.choice(n_samples, 12, replace=False)
df.loc[outlier_idx, 'reviews_count'] = np.random.randint(1000, 5000, 12)
print(f"  Аномально много отзывов: 12 товаров")

# Выбросы по доставке
outlier_idx = np.random.choice(n_samples, 10, replace=False)
df.loc[outlier_idx, 'delivery_days'] = np.random.choice([30, 45, 60], 10)
print(f"  Аномально долгая доставка: 10 товаров")

# ========== ДОБАВЛЯЕМ ДУБЛИКАТЫ ==========

duplicate_indices = np.random.choice(n_samples, 30, replace=False)
duplicates = df.iloc[duplicate_indices].copy()
df = pd.concat([df, duplicates], ignore_index=True)
print(f"\nДобавлено дубликатов: 30")

# ========== ПЕРЕМЕШИВАЕМ ==========

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ========== СОХРАНЯЕМ ==========

os.makedirs("data_uploads", exist_ok=True)

# CSV
csv_path = os.path.join("data_uploads", "marketplace_sales.csv")
df.to_csv(csv_path, index=False, encoding='utf-8')

# Excel
xlsx_path = os.path.join("data_uploads", "marketplace_sales.xlsx")
df.to_excel(xlsx_path, index=False, engine='openpyxl')

print(f"\n{'='*60}")
print(f"Датасет сохранен:")
print(f"  CSV: {csv_path}")
print(f"  Excel: {xlsx_path}")

print(f"\nХарактеристики датасета:")
print(f"  Всего записей: {len(df)}")
print(f"  Числовых колонок: {len(df.select_dtypes(include=[np.number]).columns)}")
print(f"  Категориальных колонок: {len(df.select_dtypes(include=['object']).columns)}")
print(f"  Пропусков всего: {df.isnull().sum().sum()}")
print(f"  Дубликатов: {df.duplicated().sum()}")

print(f"\nКолонки датасета:")
for col in df.columns:
    dtype = df[col].dtype
    missing = df[col].isnull().sum()
    unique = df[col].nunique()
    print(f"  {col:<20} dtype={str(dtype):<10} missing={missing:<5} unique={unique}")

print(f"\nРекомендации для анализа:")
print(f"  Целевая переменная (регрессия): sales, revenue, profit")
print(f"  Числовые признаки: price, cost, rating, discount, delivery_days, reviews_count, search_position, month")
print(f"  Категориальные для кодирования: category, brand, seller, region, delivery_type, stock_status")
print(f"  Для анализа выбросов: price, sales, rating, reviews_count, delivery_days")
print(f"  Для анализа пропусков: reviews_count, cost, stock_status")
print(f"{'='*60}")