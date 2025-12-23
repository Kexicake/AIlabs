import random
import time
import itertools
import matplotlib.pyplot as plt
import numpy as np

# Инициализация генератора случайных чисел
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Параметры задачи
NUM_FIELDS = 10      # Количество полей
NUM_CROPS = 5        # Количество культур для посева

# Данные о культурах: название, стоимость закупки за единицу, рыночная цена за единицу урожая
CROPS = [
    ("Пшеница", 50, 120),      # Название, стоимость закупки, цена продажи
    ("Кукуруза", 70, 150),
    ("Рис", 60, 130),
    ("Ячмень", 40, 100),
    ("Соя", 80, 180),
    ("Картофель", 30, 90),
    ("Подсолнечник", 90, 200),
    ("Сахарная свекла", 35, 85),
    ("Хлопок", 120, 280),
    ("Лён", 100, 220)
]

# Урожайность каждой культуры на каждом поле (тонн с гектара)
# Размер: NUM_FIELDS x NUM_CROPS
YIELD_DATA = [
    # Пшеница, Кукуруза, Рис, Ячмень, Соя, Картофель, Подсолнечник, Свекла, Хлопок, Лён
    [2.5, 3.8, 1.8, 2.2, 2.0, 15.0, 1.5, 25.0, 1.2, 0.8],   # Поле 1
    [3.0, 4.2, 2.0, 2.5, 2.3, 18.0, 1.8, 30.0, 1.5, 1.0],   # Поле 2
    [2.2, 3.5, 1.5, 2.0, 1.8, 12.0, 1.2, 20.0, 1.0, 0.7],   # Поле 3
    [2.8, 4.0, 1.9, 2.3, 2.1, 16.0, 1.6, 28.0, 1.3, 0.9],   # Поле 4
    [3.2, 4.5, 2.2, 2.7, 2.4, 20.0, 2.0, 35.0, 1.7, 1.2],   # Поле 5
    [2.0, 3.0, 1.3, 1.8, 1.5, 10.0, 1.0, 18.0, 0.8, 0.5],   # Поле 6
    [2.6, 3.9, 1.7, 2.1, 1.9, 14.0, 1.4, 22.0, 1.1, 0.8],   # Поле 7
    [3.1, 4.3, 2.1, 2.6, 2.2, 19.0, 1.9, 32.0, 1.6, 1.1],   # Поле 8
    [2.4, 3.6, 1.6, 2.1, 1.9, 13.0, 1.3, 21.0, 1.0, 0.7],   # Поле 9
    [2.9, 4.1, 2.0, 2.4, 2.2, 17.0, 1.7, 29.0, 1.4, 1.0],   # Поле 10
]

# Размеры полей (гектары)
FIELD_SIZES = [20, 25, 18, 22, 30, 15, 19, 28, 17, 24]

# Параметры генетического алгоритма
POPULATION_SIZE = 100
CROSSOVER_PROB = 0.85
MUTATION_PROB = 0.15
MAX_GENERATIONS = 80

# Класс для хранения значения приспособленности
class FitnessValue:
    def __init__(self):
        self.score = 0.0

# Представление решения (распределение культур по полям)
class AllocationSolution(list):
    def __init__(self, *args):
        super().__init__(*args)
        self.fitness = FitnessValue()

# Функция для расчета прибыли и затрат
def calculate_profit(solution):
    """
    Рассчитывает общую прибыль и затраты для данного распределения культур.
    Решение представлено как список индексов культур для каждого поля.
    """
    total_cost = 0.0
    total_revenue = 0.0
    
    for field_idx, crop_idx in enumerate(solution):
        if crop_idx < 0 or crop_idx >= len(CROPS):
            continue
            
        field_size = FIELD_SIZES[field_idx]
        crop_yield = YIELD_DATA[field_idx][crop_idx]
        
        # Получаем данные о культуре
        crop_name, purchase_cost, sale_price = CROPS[crop_idx]
        
        # Рассчитываем затраты на закупку и выручку от продажи
        field_cost = purchase_cost * field_size
        field_revenue = sale_price * crop_yield * field_size
        
        total_cost += field_cost
        total_revenue += field_revenue
    
    profit = total_revenue - total_cost
    return profit, total_cost, total_revenue

# Функция оценки приспособленности
def evaluate_fitness(solution):
    """
    Функция приспособленности: максимизирует прибыль.
    Чем выше прибыль, тем лучше решение.
    """
    profit, cost, revenue = calculate_profit(solution)
    
    # Чтобы избежать отрицательных значений приспособленности
    # и сделать отрицательную прибыль сильно невыгодной
    if profit <= 0:
        fitness = 1.0 / (abs(profit) + 1000.0)
    else:
        # Положительная прибыль - чем больше, тем лучше
        fitness = 1.0 + profit / 10000.0
    
    return fitness

# Создание случайного решения
def generate_random_solution():
    """
    Генерирует случайное распределение культур по полям.
    Каждому полю назначается случайная культура.
    """
    solution = AllocationSolution()
    for _ in range(NUM_FIELDS):
        crop_idx = random.randint(0, len(CROPS) - 1)
        solution.append(crop_idx)
    return solution

# Создание начальной популяции
def create_initial_population(size):
    """
    Создает начальную популяцию случайных решений.
    """
    population = []
    for _ in range(size):
        population.append(generate_random_solution())
    return population

# Клонирование решения
def clone_solution(solution):
    """
    Создает глубокую копию решения.
    """
    new_solution = AllocationSolution(solution[:])
    new_solution.fitness.score = solution.fitness.score
    return new_solution

# Турнирный отбор
def tournament_selection(population, num_selected, tournament_size=3):
    """
    Турнирный отбор: выбирает лучших из случайных групп.
    """
    selected = []
    
    for _ in range(num_selected):
        # Выбираем случайных участников турнира
        tournament = random.sample(population, tournament_size)
        # Выбираем победителя с наивысшей приспособленностью
        winner = max(tournament, key=lambda x: x.fitness.score)
        selected.append(winner)
    
    return selected

# Операторы кроссовера
def single_point_crossover(parent1, parent2):
    """
    Одноточечный кроссовер.
    """
    crossover_point = random.randint(1, NUM_FIELDS - 2)
    
    # Создаем потомков
    child1 = AllocationSolution(parent1[:crossover_point] + parent2[crossover_point:])
    child2 = AllocationSolution(parent2[:crossover_point] + parent1[crossover_point:])
    
    return child1, child2

def two_point_crossover(parent1, parent2):
    """
    Двухточечный кроссовер.
    """
    point1 = random.randint(1, NUM_FIELDS - 3)
    point2 = random.randint(point1 + 1, NUM_FIELDS - 1)
    
    # Создаем потомков
    child1 = AllocationSolution(parent1[:point1] + parent2[point1:point2] + parent1[point2:])
    child2 = AllocationSolution(parent2[:point1] + parent1[point1:point2] + parent2[point2:])
    
    return child1, child2

def uniform_crossover(parent1, parent2, swap_prob=0.5):
    """
    Равномерный кроссовер.
    """
    child1 = AllocationSolution()
    child2 = AllocationSolution()
    
    for i in range(NUM_FIELDS):
        if random.random() < swap_prob:
            child1.append(parent1[i])
            child2.append(parent2[i])
        else:
            child1.append(parent2[i])
            child2.append(parent1[i])
    
    return child1, child2

# Операторы мутации
def random_reset_mutation(solution, mutation_rate=0.1):
    """
    Мутация случайным сбросом: случайно изменяет культуру на поле.
    """
    mutated = clone_solution(solution)
    
    for i in range(NUM_FIELDS):
        if random.random() < mutation_rate:
            # Выбираем новую случайную культуру для этого поля
            mutated[i] = random.randint(0, len(CROPS) - 1)
    
    return mutated

def swap_mutation(solution):
    """
    Мутация обменом: меняет местами культуры двух случайных полей.
    """
    mutated = clone_solution(solution)
    
    if NUM_FIELDS >= 2:
        idx1, idx2 = random.sample(range(NUM_FIELDS), 2)
        mutated[idx1], mutated[idx2] = mutated[idx2], mutated[idx1]
    
    return mutated

def scramble_mutation(solution):
    """
    Мутация перемешиванием: случайно перемешивает культуры в подпоследовательности.
    """
    mutated = clone_solution(solution)
    
    if NUM_FIELDS >= 3:
        start = random.randint(0, NUM_FIELDS - 3)
        end = random.randint(start + 2, NUM_FIELDS - 1)
        
        # Извлекаем подпоследовательность и перемешиваем
        segment = mutated[start:end]
        random.shuffle(segment)
        
        # Возвращаем на место
        for i in range(start, end):
            mutated[i] = segment[i - start]
    
    return mutated

# Основная функция генетического алгоритма
def run_genetic_algorithm(crossover_func, mutation_func, label="", verbose=True):
    """
    Запускает генетический алгоритм с заданными операторами.
    """
    # Инициализация популяции
    population = create_initial_population(POPULATION_SIZE)
    
    # Оценка начальной популяции
    for solution in population:
        solution.fitness.score = evaluate_fitness(solution)
    
    # Статистика
    best_fitness_history = []
    avg_fitness_history = []
    best_profit_history = []
    generation = 0
    
    # Основной цикл алгоритма
    while generation < MAX_GENERATIONS:
        generation += 1
        
        # Отбор родителей
        parents = tournament_selection(population, POPULATION_SIZE)
        
        # Создание нового поколения
        offspring = []
        
        # Применение кроссовера
        for i in range(0, len(parents) - 1, 2):
            parent1 = parents[i]
            parent2 = parents[i + 1]
            
            if random.random() < CROSSOVER_PROB:
                child1, child2 = crossover_func(parent1, parent2)
            else:
                child1, child2 = clone_solution(parent1), clone_solution(parent2)
            
            offspring.extend([child1, child2])
        
        # Применение мутации
        for i in range(len(offspring)):
            if random.random() < MUTATION_PROB:
                offspring[i] = mutation_func(offspring[i])
        
        # Оценка потомков
        for solution in offspring:
            solution.fitness.score = evaluate_fitness(solution)
        
        # Замена старого поколения новым
        population = offspring
        
        # Сбор статистики
        fitness_values = [s.fitness.score for s in population]
        best_fitness = max(fitness_values)
        avg_fitness = sum(fitness_values) / len(fitness_values)
        
        best_fitness_history.append(best_fitness)
        avg_fitness_history.append(avg_fitness)
        
        # Находим лучшую прибыль в популяции
        best_profit = -float('inf')
        for solution in population:
            profit, _, _ = calculate_profit(solution)
            if profit > best_profit:
                best_profit = profit
        
        best_profit_history.append(best_profit)
        
        # Вывод прогресса
        if verbose and generation % 10 == 0:
            print(f"{label[:25]}... Поколение {generation:3d}: "
                  f"Лучшая прибыль = {best_profit:,.0f}, "
                  f"Лучший фитнес = {best_fitness:.4f}")
    
    # Возвращаем результаты
    return {
        "population": population,
        "best_fitness_history": best_fitness_history,
        "avg_fitness_history": avg_fitness_history,
        "best_profit_history": best_profit_history,
        "generations": generation
    }

# Функция для полного перебора (ограниченного)
def exhaustive_search(limit=10000):
    """
    Выполняет полный перебор всех возможных распределений.
    Для больших задач использует ограничение.
    """
    print("\nВыполняется полный перебор...")
    
    total_combinations = len(CROPS) ** NUM_FIELDS
    print(f"Всего возможных комбинаций: {total_combinations:,}")
    
    if total_combinations > limit:
        print(f"Слишком много комбинаций. Ограничиваем перебор {limit:,} случайными вариантами.")
    
    start_time = time.time()
    best_profit = -float('inf')
    best_solution = None
    tested = 0
    
    if total_combinations <= limit:
        # Полный перебор
        for solution in itertools.product(range(len(CROPS)), repeat=NUM_FIELDS):
            profit, cost, revenue = calculate_profit(solution)
            if profit > best_profit:
                best_profit = profit
                best_solution = solution
            tested += 1
    else:
        # Случайный перебор ограниченного количества вариантов
        while tested < limit:
            solution = tuple(random.randint(0, len(CROPS) - 1) for _ in range(NUM_FIELDS))
            profit, cost, revenue = calculate_profit(solution)
            if profit > best_profit:
                best_profit = profit
                best_solution = solution
            tested += 1
    
    elapsed_time = time.time() - start_time
    
    return best_solution, best_profit, tested, elapsed_time

# Настройки экспериментов
experiments = [
    ("Одноточечный кроссовер + случайный сброс", single_point_crossover, 
     lambda x: random_reset_mutation(x, mutation_rate=0.1)),
    
    ("Одноточечный кроссовер + обмен", single_point_crossover, 
     swap_mutation),
    
    ("Двухточечный кроссовер + случайный сброс", two_point_crossover, 
     lambda x: random_reset_mutation(x, mutation_rate=0.1)),
    
    ("Двухточечный кроссовер + перемешивание", two_point_crossover, 
     scramble_mutation),
    
    ("Равномерный кроссовер + обмен", 
     lambda p1, p2: uniform_crossover(p1, p2, swap_prob=0.5), 
     swap_mutation),
    
    ("Равномерный кроссовер + перемешивание", 
     lambda p1, p2: uniform_crossover(p1, p2, swap_prob=0.5), 
     scramble_mutation),
]

# Основная программа
def main():
    print("=" * 80)
    print("ГЕНЕТИЧЕСКИЙ АЛГОРИТМ ДЛЯ ОПТИМИЗАЦИИ РАСПРЕДЕЛЕНИЯ СЕЛЬСКОХОЗЯЙСТВЕННЫХ КУЛЬТУР")
    print("=" * 80)
    
    # Вывод информации о задаче
    print(f"\nПАРАМЕТРЫ ЗАДАЧИ:")
    print(f"Количество полей: {NUM_FIELDS}")
    print(f"Количество культур: {len(CROPS)}")
    
    print(f"\nРАЗМЕРЫ ПОЛЕЙ (гектары):")
    for i, size in enumerate(FIELD_SIZES, 1):
        print(f"  Поле {i}: {size} га")
    
    print(f"\nДОСТУПНЫЕ КУЛЬТУРЫ:")
    for i, (name, cost, price) in enumerate(CROPS, 1):
        print(f"  {i:2d}. {name:15s} Закупка: {cost:5.0f} руб/га, Продажа: {price:5.0f} руб/т")
    
    print("\n" + "=" * 80)
    print("ЗАПУСК ЭКСПЕРИМЕНТОВ С ГЕНЕТИЧЕСКИМ АЛГОРИТМОМ")
    print("=" * 80)
    
    # Запуск экспериментов
    results = {}
    total_start_time = time.time()
    
    for exp_name, crossover_func, mutation_func in experiments:
        print(f"\n▶ Эксперимент: {exp_name}")
        result = run_genetic_algorithm(crossover_func, mutation_func, label=exp_name, verbose=True)
        results[exp_name] = result
    
    total_end_time = time.time()
    
    # Визуализация результатов
    print("\n" + "=" * 80)
    print("ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ")
    print("=" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # График 1: Лучшая прибыль по поколениям
    ax1 = axes[0, 0]
    for exp_name, data in results.items():
        profits = data["best_profit_history"]
        ax1.plot(profits, label=exp_name[:20], linewidth=2, alpha=0.8)
    ax1.set_xlabel("Поколение")
    ax1.set_ylabel("Лучшая прибыль (руб)")
    ax1.set_title("Динамика лучшей прибыли")
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(style='plain', axis='y')
    
    # График 2: Лучшая приспособленность по поколениям
    ax2 = axes[0, 1]
    for exp_name, data in results.items():
        fitness = data["best_fitness_history"]
        ax2.plot(fitness, label=exp_name[:20], linewidth=2, alpha=0.8)
    ax2.set_xlabel("Поколение")
    ax2.set_ylabel("Лучшая приспособленность")
    ax2.set_title("Динамика лучшей приспособленности")
    ax2.legend(fontsize=9, loc='lower right')
    ax2.grid(True, alpha=0.3)
    
    # График 3: Средняя приспособленность по поколениям
    ax3 = axes[1, 0]
    for exp_name, data in results.items():
        avg_fitness = data["avg_fitness_history"]
        ax3.plot(avg_fitness, label=exp_name[:20], linewidth=2, alpha=0.8)
    ax3.set_xlabel("Поколение")
    ax3.set_ylabel("Средняя приспособленность")
    ax3.set_title("Динамика средней приспособленности")
    ax3.legend(fontsize=9, loc='lower right')
    ax3.grid(True, alpha=0.3)
    
    # График 4: Сравнение конечных результатов
    ax4 = axes[1, 1]
    experiment_names = []
    final_profits = []
    
    for exp_name, data in results.items():
        if data["best_profit_history"]:
            best_profit = max(data["best_profit_history"])
            experiment_names.append(exp_name[:15])
            final_profits.append(best_profit)
    
    if final_profits:
        bars = ax4.bar(experiment_names, final_profits, color='skyblue', alpha=0.7)
        ax4.set_xlabel("Эксперимент")
        ax4.set_ylabel("Лучшая прибыль (руб)")
        ax4.set_title("Сравнение лучших результатов по экспериментам")
        ax4.tick_params(axis='x', rotation=45)
        ax4.ticklabel_format(style='plain', axis='y')
        
        # Добавляем значения на столбцы
        for bar, profit in zip(bars, final_profits):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(final_profits)*0.01,
                    f'{profit:,.0f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()
    
    # Анализ лучших решений из каждого эксперимента
    print("\n" + "=" * 80)
    print("АНАЛИЗ ЛУЧШИХ РЕШЕНИЙ ИЗ КАЖДОГО ЭКСПЕРИМЕНТА")
    print("=" * 80)
    
    overall_best_solution = None
    overall_best_profit = -float('inf')
    overall_best_exp = ""
    
    for exp_name, data in results.items():
        population = data["population"]
        
        # Находим лучшее решение в популяции
        best_solution = None
        best_profit = -float('inf')
        
        for solution in population:
            profit, cost, revenue = calculate_profit(solution)
            if profit > best_profit:
                best_profit = profit
                best_solution = solution
        
        if best_solution is not None:
            print(f"\n✓ {exp_name}")
            print(f"  Прибыль: {best_profit:,.0f} руб")
            print(f"  Затраты: {cost:,.0f} руб")
            print(f"  Выручка: {revenue:,.0f} руб")
            
            # Распределение культур
            print(f"  Распределение культур по полям:")
            
            crop_counts = {}
            for i in range(NUM_FIELDS):
                crop_idx = best_solution[i]
                crop_name = CROPS[crop_idx][0]
                crop_counts[crop_name] = crop_counts.get(crop_name, 0) + 1
            
            for crop_name, count in sorted(crop_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"    {crop_name}: {count} полей")
            
            # Обновляем лучшее общее решение
            if best_profit > overall_best_profit:
                overall_best_profit = best_profit
                overall_best_solution = best_solution
                overall_best_exp = exp_name
    
    # Полный перебор для сравнения
    print("\n" + "=" * 80)
    print("ПОЛНЫЙ ПЕРЕБОР ДЛЯ СРАВНЕНИЯ")
    print("=" * 80)
    
    best_brute_solution, best_brute_profit, tested_count, brute_time = exhaustive_search(limit=50000)
    
    if best_brute_solution is not None:
        brute_cost = calculate_profit(best_brute_solution)[1]
        brute_revenue = calculate_profit(best_brute_solution)[2]
        
        print(f"\nЛучшее решение (полный перебор):")
        print(f"  Прибыль: {best_brute_profit:,.0f} руб")
        print(f"  Затраты: {brute_cost:,.0f} руб")
        print(f"  Выручка: {brute_revenue:,.0f} руб")
        print(f"  Проверено комбинаций: {tested_count:,}")
        print(f"  Время выполнения: {brute_time:.2f} сек")
        
        # Распределение культур
        print(f"  Распределение культур:")
        crop_counts = {}
        for i in range(NUM_FIELDS):
            crop_idx = best_brute_solution[i]
            crop_name = CROPS[crop_idx][0]
            crop_counts[crop_name] = crop_counts.get(crop_name, 0) + 1
        
        for crop_name, count in sorted(crop_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"    {crop_name}: {count} полей")
    
    print(f"\nОбщее время работы ГА: {total_end_time - total_start_time:.2f} сек")
    
    # Итоговое сравнение
    print("\n" + "=" * 80)
    print("ИТОГОВОЕ СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("=" * 80)
    
    if overall_best_solution is not None:
        print(f"\nЛУЧШЕЕ РЕШЕНИЕ (Генетический алгоритм, эксперимент: '{overall_best_exp[:30]}...'):")
        print(f"Прибыль: {overall_best_profit:,.0f} руб")
        
        # Подробное распределение по полям
        print(f"\nПОДРОБНОЕ РАСПРЕДЕЛЕНИЕ КУЛЬТУР ПО ПОЛЯМ:")
        print("-" * 60)
        print(f"{'Поле':<8} {'Площадь':<10} {'Культура':<15} {'Урожайность':<12} {'Затраты':<12} {'Выручка':<12} {'Прибыль':<12}")
        print("-" * 60)
        
        total_field_profit = 0
        for i in range(NUM_FIELDS):
            crop_idx = overall_best_solution[i]
            crop_name, purchase_cost, sale_price = CROPS[crop_idx]
            field_size = FIELD_SIZES[i]
            crop_yield = YIELD_DATA[i][crop_idx]
            
            field_cost = purchase_cost * field_size
            field_revenue = sale_price * crop_yield * field_size
            field_profit = field_revenue - field_cost
            
            total_field_profit += field_profit
            
            print(f"{i+1:<8} {field_size:<10.0f} {crop_name:<15} {crop_yield:<12.1f} "
                  f"{field_cost:<12,.0f} {field_revenue:<12,.0f} {field_profit:<12,.0f}")
        
        print("-" * 60)
        print(f"{'ИТОГО':<33} {'':<12} {sum(FIELD_SIZES):<10.0f} "
              f"{calculate_profit(overall_best_solution)[1]:<12,.0f} "
              f"{calculate_profit(overall_best_solution)[2]:<12,.0f} "
              f"{overall_best_profit:<12,.0f}")
        
        # Сравнение с полным перебором
        if best_brute_solution is not None:
            print(f"\nСРАВНЕНИЕ С ПОЛНЫМ ПЕРЕБОРОМ:")
            print(f"  Генетический алгоритм: {overall_best_profit:,.0f} руб")
            print(f"  Полный перебор: {best_brute_profit:,.0f} руб")
            
            if best_brute_profit > 0:
                difference = overall_best_profit - best_brute_profit
                percentage = (difference / best_brute_profit) * 100
                
                print(f"  Разница: {difference:+,.0f} руб ({percentage:+.1f}%)")
                
                if percentage >= 0:
                    print(f"  ✅ Генетический алгоритм показал равный или лучший результат!")
                elif percentage >= -5:
                    print(f"  ⚠ Генетический алгоритм показал близкий результат")
                else:
                    print(f"  ❗ Генетический алгоритм уступил полному перебору")
            else:
                print("  Примечание: Прибыль от полного перебора неположительна")
        
        # Рекомендации
        print(f"\nРЕКОМЕНДАЦИИ:")
        print(f"1. Общая площадь обработки: {sum(FIELD_SIZES):,.0f} га")
        print(f"2. Средняя прибыль с гектара: {overall_best_profit/sum(FIELD_SIZES):,.0f} руб/га")
        
        # Анализ эффективности культур
        crop_efficiency = {}
        for i in range(len(CROPS)):
            crop_name = CROPS[i][0]
            # Рассчитываем среднюю прибыльность культуры
            total_profit_for_crop = 0
            count_for_crop = 0
            
            for field_idx in range(NUM_FIELDS):
                if overall_best_solution[field_idx] == i:
                    field_size = FIELD_SIZES[field_idx]
                    crop_yield = YIELD_DATA[field_idx][i]
                    purchase_cost, sale_price = CROPS[i][1], CROPS[i][2]
                    
                    profit = sale_price * crop_yield * field_size - purchase_cost * field_size
                    total_profit_for_crop += profit
                    count_for_crop += 1
            
            if count_for_crop > 0:
                crop_efficiency[crop_name] = total_profit_for_crop / count_for_crop
        
        print(f"3. Самые прибыльные культуры в решении:")
        for crop_name, efficiency in sorted(crop_efficiency.items(), key=lambda x: x[1], reverse=True)[:3]:
            print(f"   - {crop_name}: {efficiency:,.0f} руб/поле в среднем")
    
    else:
        print("Генетический алгоритм не нашел приемлемых решений.")
    
    print("\n" + "=" * 80)
    print("ЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("=" * 80)

# Запуск основной программы
if __name__ == "__main__":
    main()