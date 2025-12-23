import numpy as np
import matplotlib.pyplot as plt

def trapezoidal_membership(x, a, b, c, d):
    """Трапециевидная функция принадлежности"""
    if x < a or x > d:
        return 0.0
    elif a <= x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    elif b < x < c:
        return 1.0
    elif c <= x <= d:
        return (d - x) / (d - c) if d != c else 1.0

def fuzzy_implication(mu_A, mu_B):
    """Импликация нечетких множеств через минимум"""
    return np.minimum(mu_A, mu_B)

def main():
    # Входные данные как в примере - без ввода с клавиатуры
    # Пример из предметной области "Вес человека по росту"
    
    # Диапазон значений (рост в см)
    x_values = np.linspace(150, 200, 400)
    
    # Параметры трапециевидных функций как в примере
    # Множество A: "Средний рост"
    a1, b1, c1, d1 = 160, 165, 175, 180
    
    # Множество B: "Высокий рост"
    a2, b2, c2, d2 = 170, 175, 185, 190
    
    # Четкие объекты для анализа
    objects = [160, 165, 170, 175, 180, 185, 190]
    
    # Рассчитываем функции принадлежности
    mu_A_values = [trapezoidal_membership(x, a1, b1, c1, d1) for x in x_values]
    mu_B_values = [trapezoidal_membership(x, a2, b2, c2, d2) for x in x_values]
    
    # Выполняем операцию импликации
    mu_implication_values = fuzzy_implication(mu_A_values, mu_B_values)
    
    # Визуализация 1: Исходные множества
    plt.figure(figsize=(14, 10))
    
    plt.subplot(2, 1, 1)
    plt.plot(x_values, mu_A_values, 'b-', linewidth=3, label='Множество A: "Средний рост"')
    plt.plot(x_values, mu_B_values, 'g-', linewidth=3, label='Множество B: "Высокий рост"')
    plt.title('Исходные нечеткие множества', fontsize=16)
    plt.xlabel('Рост (см)', fontsize=12)
    plt.ylabel('Степень принадлежности μ(x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Отмечаем четкие объекты
    for x in objects:
        mu_A = trapezoidal_membership(x, a1, b1, c1, d1)
        mu_B = trapezoidal_membership(x, a2, b2, c2, d2)
        plt.scatter(x, mu_A, color='blue', s=80, zorder=5)
        plt.scatter(x, mu_B, color='green', s=80, zorder=5)
        plt.text(x, min(mu_A, mu_B)-0.05, f'{x}см', 
                ha='center', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", 
                facecolor="yellow", alpha=0.7))
    
    # Визуализация 2: Результат импликации
    plt.subplot(2, 1, 2)
    plt.plot(x_values, mu_implication_values, 'r-', linewidth=3, label='Импликация A→B: "Если средний рост, то высокий рост"')
    plt.fill_between(x_values, 0, mu_implication_values, alpha=0.3, color='red')
    plt.title('Результат импликации A→B (минимум μ_A и μ_B)', fontsize=16)
    plt.xlabel('Рост (см)', fontsize=12)
    plt.ylabel('Степень принадлежности μ(x)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Отмечаем четкие объекты на втором графике
    for x in objects:
        mu_A = trapezoidal_membership(x, a1, b1, c1, d1)
        mu_B = trapezoidal_membership(x, a2, b2, c2, d2)
        mu_imp = min(mu_A, mu_B)
        plt.scatter(x, mu_imp, color='red', s=100, zorder=5)
        plt.text(x, mu_imp+0.03, f'μ={mu_imp:.2f}', 
                ha='center', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", 
                facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    # Вывод таблицы результатов
    print("=" * 70)
    print("РЕЗУЛЬТАТЫ ОПЕРАЦИИ ИМПЛИКАЦИИ НЕЧЕТКИХ МНОЖЕСТВ")
    print("=" * 70)
    print("\nПараметры функций принадлежности:")
    print(f"Множество A (Средний рост): a={a1}, b={b1}, c={c1}, d={d1}")
    print(f"Множество B (Высокий рост): a={a2}, b={b2}, c={c2}, d={d2}")
    
    print("\n" + "=" * 70)
    print(f"{'Рост (см)':<12} {'μ_A(x)':<12} {'μ_B(x)':<12} {'Импликация A→B':<20}")
    print("-" * 70)
    
    for x in objects:
        mu_A = trapezoidal_membership(x, a1, b1, c1, d1)
        mu_B = trapezoidal_membership(x, a2, b2, c2, d2)
        mu_imp = min(mu_A, mu_B)
        print(f"{x:<12} {mu_A:<12.3f} {mu_B:<12.3f} {mu_imp:<20.3f}")
    
    print("\nИнтерпретация:")
    print("Импликация A→B означает: 'Если человек имеет средний рост, то он имеет высокий рост'")
    print("Операция выполнена через минимум: μ_A→B(x) = min(μ_A(x), μ_B(x))")
    print("\nПример: Для роста 170 см:")
    mu_A_170 = trapezoidal_membership(170, a1, b1, c1, d1)
    mu_B_170 = trapezoidal_membership(170, a2, b2, c2, d2)
    print(f"μ_A(170) = {mu_A_170:.3f} (степень принадлежности к 'Средний рост')")
    print(f"μ_B(170) = {mu_B_170:.3f} (степень принадлежности к 'Высокий рост')")
    print(f"Импликация A→B(170) = min({mu_A_170:.3f}, {mu_B_170:.3f}) = {min(mu_A_170, mu_B_170):.3f}")

if __name__ == "__main__":
    main()