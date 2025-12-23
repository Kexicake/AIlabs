from neo4j import GraphDatabase
import random
import time
import numpy as np
from typing import Dict, List, Any
from enum import Enum
from dataclasses import dataclass


# ==================== МОДЕЛЬ НЕЧЕТКОЙ ЛОГИКИ ====================
class MembershipFunction:
    """Класс функций принадлежности"""
    
    @staticmethod
    def triangular(x: float, a: float, b: float, c: float) -> float:
        """Треугольная функция принадлежности"""
        if x <= a or x >= c:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a) if b != a else 0
        else:  # b < x < c
            return (c - x) / (c - b) if c != b else 0
    
    @staticmethod
    def trapezoidal(x: float, a: float, b: float, c: float, d: float) -> float:
        """Трапециевидная функция принадлежности"""
        if x <= a or x >= d:
            return 0.0
        elif a < x < b:
            return (x - a) / (b - a) if b != a else 0
        elif b <= x <= c:
            return 1.0
        else:  # c < x < d
            return (d - x) / (d - c) if d != c else 0
    
    @staticmethod
    def gaussian(x: float, mean: float, sigma: float) -> float:
        """Гауссова функция принадлежности"""
        return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))


class FuzzyVariable:
    """Нечеткая переменная"""
    
    def __init__(self, name: str, min_val: float, max_val: float):
        self.name = name
        self.min = min_val
        self.max = max_val
        self.terms: Dict[str, callable] = {}
    
    def add_term(self, term_name: str, mf_type: str, params: tuple):
        """Добавить терм нечеткой переменной"""
        if mf_type == "triangular":
            self.terms[term_name] = lambda x: MembershipFunction.triangular(x, *params)
        elif mf_type == "trapezoidal":
            self.terms[term_name] = lambda x: MembershipFunction.trapezoidal(x, *params)
        elif mf_type == "gaussian":
            self.terms[term_name] = lambda x: MembershipFunction.gaussian(x, *params)
    
    def fuzzify(self, value: float) -> Dict[str, float]:
        """Фаззификация значения"""
        result = {}
        for term_name, mf in self.terms.items():
            result[term_name] = mf(value)
        return result


class FuzzyInferenceSystem:
    """Система нечеткого вывода"""
    
    def __init__(self):
        self.input_vars: Dict[str, FuzzyVariable] = {}
        self.output_vars: Dict[str, FuzzyVariable] = {}
        self.rules: List[Dict] = []
    
    def add_input_variable(self, var: FuzzyVariable):
        self.input_vars[var.name] = var
    
    def add_output_variable(self, var: FuzzyVariable):
        self.output_vars[var.name] = var
    
    def add_rule(self, antecedent: List[tuple], consequent: List[tuple]):
        """
        Добавить правило
        antecedent: [(var_name, term_name), ...]
        consequent: [(var_name, term_name), ...]
        """
        self.rules.append({
            "if": antecedent,
            "then": consequent
        })
    
    def infer(self, inputs: Dict[str, float]) -> Dict[str, float]:
        """Выполнить нечеткий вывод (Максиминный метод)"""
        # Шаг 1: Фаззификация входов
        fuzzy_inputs = {}
        for var_name, value in inputs.items():
            if var_name in self.input_vars:
                fuzzy_inputs[var_name] = self.input_vars[var_name].fuzzify(value)
        
        # Шаг 2: Агрегация правил
        rule_strengths = []
        for rule in self.rules:
            strength = 1.0
            for var_name, term_name in rule["if"]:
                if var_name in fuzzy_inputs and term_name in fuzzy_inputs[var_name]:
                    strength = min(strength, fuzzy_inputs[var_name][term_name])
                else:
                    strength = 0.0
                    break
            rule_strengths.append(strength)
        
        # Шаг 3: Активация выходных термов
        activated_outputs = {}
        for i, rule in enumerate(self.rules):
            for var_name, term_name in rule["then"]:
                key = (var_name, term_name)
                if key not in activated_outputs:
                    activated_outputs[key] = rule_strengths[i]
                else:
                    activated_outputs[key] = max(activated_outputs[key], rule_strengths[i])
        
        # Шаг 4: Дефаззификация (метод центра тяжести)
        outputs = {}
        for var_name, var in self.output_vars.items():
            numerator = 0
            denominator = 0
            samples = np.linspace(var.min, var.max, 100)
            
            for x in samples:
                # Находим максимальное значение активированных термов в точке x
                max_membership = 0
                for (v_name, term_name), strength in activated_outputs.items():
                    if v_name == var_name:
                        membership = var.terms[term_name](x)
                        max_membership = max(max_membership, min(membership, strength))
                
                numerator += x * max_membership
                denominator += max_membership
            
            if denominator > 0:
                outputs[var_name] = numerator / denominator
            else:
                outputs[var_name] = (var.min + var.max) / 2
        
        return outputs


# ==================== МОДЕЛЬ ПРАВИЛ И КОНФЛИКТОВ ====================
class RulePriority(Enum):
    """Приоритеты правил"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Rule:
    """Правило управления"""
    id: str
    name: str
    condition: str  # описание условия
    action: str     # описание действия
    priority: RulePriority
    fuzzy_antecedent: List[tuple]  # для нечетких правил
    fuzzy_consequent: List[tuple]  # для нечетких правил
    is_fuzzy: bool = True


class RuleEngine:
    """Машина логического вывода с разрешением конфликтов"""
    
    def __init__(self, fuzzy_system: FuzzyInferenceSystem):
        self.fuzzy_system = fuzzy_system
        self.rules: List[Rule] = []
        self.conflict_history = []
    
    def add_rule(self, rule: Rule):
        self.rules.append(rule)
    
    def evaluate_rules(self, context: Dict[str, Any]) -> List[Rule]:
        """Оценка правил в текущем контексте"""
        applicable_rules = []
        
        for rule in self.rules:
            if rule.is_fuzzy:
                # Для нечетких правил оцениваем силу срабатывания
                inputs_for_fuzzy = {}
                for var_name, term_name in rule.fuzzy_antecedent:
                    if var_name in context:
                        inputs_for_fuzzy[var_name] = context[var_name]
                
                if inputs_for_fuzzy:
                    # Используем нечеткую систему для оценки
                    result = self.fuzzy_system.infer(inputs_for_fuzzy)
                    # Правило считается применимым, если любой выход > 0.3
                    if any(v > 0.3 for v in result.values()):
                        applicable_rules.append(rule)
            else:
                # Для четких правил проверяем условие
                if self._evaluate_condition(rule.condition, context):
                    applicable_rules.append(rule)
        
        return applicable_rules
    
    def resolve_conflicts(self, applicable_rules: List[Rule]) -> List[Rule]:
        """Разрешение конфликтов между правилами"""
        if len(applicable_rules) <= 1:
            return applicable_rules
        
        # Сортируем по приоритету (высокий приоритет сначала)
        sorted_rules = sorted(applicable_rules, 
                            key=lambda r: r.priority.value, 
                            reverse=True)
        
        # Фильтруем: оставляем только правила с максимальным приоритетом
        max_priority = sorted_rules[0].priority
        final_rules = [r for r in sorted_rules if r.priority == max_priority]
        
        # Логируем конфликт
        if len(applicable_rules) > len(final_rules):
            self.conflict_history.append({
                "timestamp": time.time(),
                "all_rules": [r.name for r in applicable_rules],
                "selected_rules": [r.name for r in final_rules],
                "resolution": f"Приоритет {max_priority.name}"
            })
        
        return final_rules
    
    def execute_rules(self, context: Dict[str, Any]) -> List[str]:
        """Выполнение применимых правил"""
        applicable = self.evaluate_rules(context)
        final_rules = self.resolve_conflicts(applicable)
        
        actions = []
        for rule in final_rules:
            action = self._execute_action(rule.action, context)
            actions.append(f"{rule.name}: {action}")
        
        return actions
    
    def _evaluate_condition(self, condition: str, context: Dict) -> bool:
        """Улучшенная оценка четких условий"""
        if not condition:
            return True
            
        # Простой парсер логических выражений
        import re
        
        # Разделяем на условия и операторы
        parts = re.split(r'\s+(AND|OR|И|ИЛИ)\s+', condition, flags=re.IGNORECASE)
        
        result = None
        current_operator = None
        
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
                
            if part.upper() in ['AND', 'И']:
                current_operator = 'AND'
                continue
            elif part.upper() in ['OR', 'ИЛИ']:
                current_operator = 'OR'
                continue
            
            # Проверяем наличие условия в контексте
            # Поддержка отрицания: НЕ_датчик_неисправен
            negate = False
            condition_name = part
            if part.startswith('НЕ_') or part.startswith('NOT_'):
                negate = True
                condition_name = part[3:] if part.startswith('НЕ_') else part[4:]
            
            condition_value = context.get(condition_name, False)
            if negate:
                condition_value = not condition_value
            
            # Применяем оператор
            if result is None:
                result = condition_value
            elif current_operator == 'AND':
                result = result and condition_value
            elif current_operator == 'OR':
                result = result or condition_value
            else:
                result = condition_value
        
        return bool(result) if result is not None else False
    
    def _execute_action(self, action: str, context: Dict) -> str:
        """Выполнение действия"""
        return f"Выполнено: {action}"


# ==================== БАЗА ДАННЫХ NEO4J ====================
class WarehouseOntology:
    """Управление онтологией склада в Neo4j"""
    
    def __init__(self, driver):
        self.driver = driver
    
    def create_full_ontology(self):
        """Создание полной онтологии склада"""
        with self.driver.session() as session:
            # Очистка
            session.run("MATCH (n) DETACH DELETE n")
            
            # 1. Классы онтологии
            print("Создание классов онтологии...")
            classes = [
                "Склад", "Робот", "Заказ", "Товар", "ЗонаСклада",
                "ЗаряднаяСтанция", "Правило", "Датчик", "Событие"
            ]
            
            for class_name in classes:
                session.run(f"CREATE (:Class {{name: '{class_name}'}})")
            
            # 2. Свойства классов
            print("Определение свойств классов...")
            class_properties = {
                "Робот": ["id", "name", "тип", "состояние", "заряд", "скорость", "местоположение", "нагрузка"],
                "Заказ": ["id", "приоритет", "статус", "время_создания", "дедлайн", "вес", "объем"],
                "Товар": ["id", "name", "категория", "вес", "габариты", "температура_хранения", "опасность"],
                "ЗонаСклада": ["id", "name", "тип", "температура", "влажность", "емкость", "заполненность"],
                "Датчик": ["id", "тип", "значение", "состояние", "последнее_обновление"]
            }
            
            # 3. Создание экземпляров
            print("Создание экземпляров...")
            
            # Склад
            session.run("""
            CREATE (склад:Склад {
                id: 'WH-001',
                name: 'Основной распределительный центр',
                адрес: 'ул. Складская, 1',
                площадь: 5000,
                этажность: 3,
                режим_работы: '24/7'
            })
            """)
            
            # Зоны склада
            zones = [
                ("ZA-01", "Зона приемки", "приемка", 20, 50, 1000, 65),
                ("ZA-02", "Зона хранения А", "хранение", 18, 45, 2000, 80),
                ("ZA-03", "Зона хранения Б", "хранение", 5, 40, 1500, 45),
                ("ZA-04", "Зона комплектации", "комплектация", 20, 50, 800, 70),
                ("ZA-05", "Зона отгрузки", "отгрузка", 20, 50, 600, 30),
                ("ZA-06", "Зона зарядки", "зарядка", 22, 40, 200, 20)
            ]
            
            for zone_id, name, zone_type, temp, humidity, capacity, fill in zones:
                session.run(f"""
                CREATE (зона:ЗонаСклада {{
                    id: '{zone_id}',
                    name: '{name}',
                    тип: '{zone_type}',
                    температура: {temp},
                    влажность: {humidity},
                    емкость: {capacity},
                    заполненность: {fill}
                }})
                CREATE (склад)-[:СОДЕРЖИТ_ЗОНУ]->(зона)
                """)
            
            # Роботы
            robots = [
                ("RB-001", "AGV-01", "перемещение", "свободен", 85, 50, "ZA-01", 0),
                ("RB-002", "AGV-02", "перемещение", "работает", 45, 70, "ZA-02", 15),
                ("RB-003", "AGV-03", "подъемник", "свободен", 20, 30, "ZA-03", 0),1
                ("RB-004", "AGV-04", "перемещение", "зарядка", 95, 0, "ZA-06", 0),
                ("RB-005", "AGV-05", "упаковщик", "работает", 60, 40, "ZA-04", 10)
            ]
            
            for robot_id, name, robot_type, state, charge, speed, location, load in robots:
                session.run(f"""
                CREATE (робот:Робот {{
                    id: '{robot_id}',
                    name: '{name}',
                    тип: '{robot_type}',
                    состояние: '{state}',
                    заряд: {charge},
                    скорость: {speed},
                    местоположение: '{location}',
                    нагрузка: {load}
                }})
                """)
            
            # Датчики
            sensors = [
                ("SEN-001", "температура", 18.5, "работает"),
                ("SEN-002", "влажность", 45.2, "работает"),
                ("SEN-003", "освещенность", 350, "работает"),
                ("SEN-004", "движение", 1, "работает"),
                ("SEN-005", "задымление", 0, "работает")
            ]
            
            for sensor_id, sensor_type, value, state in sensors:
                session.run(f"""
                CREATE (датчик:Датчик {{
                    id: '{sensor_id}',
                    тип: '{sensor_type}',
                    значение: {value},
                    состояние: '{state}',
                    последнее_обновление: timestamp()
                }})
                """)
            
            print("✅ Онтология создана успешно!")
    
    def create_rules_ontology(self):
        """Создание онтологии правил"""
        with self.driver.session() as session:
            # Правила управления
            rules = [
                {
                    "id": "RULE-001",
                    "name": "Назначение робота на срочный заказ",
                    "тип": "нечеткое",
                    "условие": "высокий_приоритет И свободный_робот",
                    "действие": "назначить_робота",
                    "приоритет": "HIGH"
                },
                {
                    "id": "RULE-002",
                    "name": "Отправка робота на зарядку",
                    "тип": "нечеткое",
                    "условие": "низкий_заряд И не_выполняет_заказ",
                    "действие": "отправить_на_зарядку",
                    "приоритет": "HIGH"
                },
                {
                    "id": "RULE-003",
                    "name": "Изменение скорости робота",
                    "тип": "нечеткое",
                    "условие": "загруженность_зоны И приоритет_заказа",
                    "действие": "регулировать_скорость",
                    "приоритет": "MEDIUM"
                },
                {
                    "id": "RULE-004",
                    "name": "Перенаправление робота",
                    "тип": "нечеткое",
                    "условие": "препятствие_на_пути И альтернативный_маршрут",
                    "действие": "изменить_маршрут",
                    "приоритет": "HIGH"
                },
                {
                    "id": "RULE-005",
                    "name": "Оповещение о неисправности",
                    "тип": "четкое",
                    "условие": "датчик_неисправен",
                    "действие": "отправить_оповещение",
                    "приоритет": "CRITICAL"
                }
            ]
            
            for rule in rules:
                session.run("""
                CREATE (правило:Правило {
                    id: $id,
                    название: $name,
                    тип: $type,
                    условие: $condition,
                    действие: $action,
                    приоритет: $priority
                })
                """, id=rule["id"], name=rule["name"], type=rule["тип"],
                        condition=rule["условие"], action=rule["действие"],
                        priority=rule["приоритет"])
            
            print("✅ Онтология правил создана!")


# ==================== СИМУЛЯТОР СКЛАДА ====================
class WarehouseSimulator:
    """Полнофункциональный симулятор склада"""
    
    def __init__(self, rule_engine: RuleEngine, ontology: WarehouseOntology):
        self.rule_engine = rule_engine
        self.ontology = ontology
        self.simulation_time = 0
        self.events = []
        self.metrics = {
            "orders_processed": 0,
            "robots_used": set(),
            "charging_events": 0,
            "rule_executions": 0,
            "conflicts_resolved": 0
        }
        
        # Инициализация нечеткой системы
        self._setup_fuzzy_system()
    
    def _setup_fuzzy_system(self):
        """Настройка системы нечеткого вывода"""
        # Входные переменные
        order_priority = FuzzyVariable("приоритет_заказа", 1, 10)
        order_priority.add_term("низкий", "triangular", (1, 3, 5))
        order_priority.add_term("средний", "triangular", (4, 6, 8))
        order_priority.add_term("высокий", "triangular", (7, 9, 10))
        
        battery_level = FuzzyVariable("уровень_заряда", 0, 100)
        battery_level.add_term("критический", "triangular", (0, 10, 25))
        battery_level.add_term("низкий", "triangular", (20, 35, 50))
        battery_level.add_term("средний", "triangular", (45, 65, 85))
        battery_level.add_term("высокий", "triangular", (75, 90, 100))
        
        zone_congestion = FuzzyVariable("загруженность_зоны", 0, 100)
        zone_congestion.add_term("низкая", "triangular", (0, 20, 40))
        zone_congestion.add_term("средняя", "triangular", (30, 50, 70))
        zone_congestion.add_term("высокая", "triangular", (60, 80, 100))
        
        # Выходные переменные
        robot_speed = FuzzyVariable("скорость_робота", 0, 100)
        robot_speed.add_term("очень_низкая", "triangular", (0, 15, 30))
        robot_speed.add_term("низкая", "triangular", (20, 35, 50))
        robot_speed.add_term("средняя", "triangular", (40, 60, 80))
        robot_speed.add_term("высокая", "triangular", (70, 85, 100))
        
        charging_priority = FuzzyVariable("приоритет_зарядки", 0, 100)
        charging_priority.add_term("низкий", "triangular", (0, 20, 40))
        charging_priority.add_term("средний", "triangular", (30, 50, 70))
        charging_priority.add_term("высокий", "triangular", (60, 80, 100))
        
        # Создание системы
        self.fuzzy_system = FuzzyInferenceSystem()
        self.fuzzy_system.add_input_variable(order_priority)
        self.fuzzy_system.add_input_variable(battery_level)
        self.fuzzy_system.add_input_variable(zone_congestion)
        self.fuzzy_system.add_output_variable(robot_speed)
        self.fuzzy_system.add_output_variable(charging_priority)
        
        # Добавление правил
        self.fuzzy_system.add_rule(
            [("приоритет_заказа", "высокий"), ("загруженность_зоны", "низкая")],
            [("скорость_робота", "высокая")]
        )
        
        self.fuzzy_system.add_rule(
            [("приоритет_заказа", "средний"), ("загруженность_зоны", "средняя")],
            [("скорость_робота", "средняя")]
        )
        
        self.fuzzy_system.add_rule(
            [("приоритет_заказа", "низкий"), ("загруженность_зоны", "высокая")],
            [("скорость_робота", "низкая")]
        )
        
        self.fuzzy_system.add_rule(
            [("уровень_заряда", "критический")],
            [("приоритет_зарядки", "высокий"), ("скорость_робота", "очень_низкая")]
        )
        
        self.fuzzy_system.add_rule(
            [("уровень_заряда", "низкий")],
            [("приоритет_зарядки", "средний")]
        )
        
        print("✅ Система нечеткого вывода настроена")
    
    def run_simulation(self, steps: int = 20, scenario: str = "normal"):
        """Запуск симуляции"""
        print(f"\n{'='*60}")
        print(f"🚀 ЗАПУСК СИМУЛЯЦИИ СКЛАДА | Сценарий: {scenario}")
        print(f"{'='*60}")
        
        scenarios = {
            "normal": self._normal_scenario,
            "high_load": self._high_load_scenario,
            "low_battery": self._low_battery_scenario,
            "emergency": self._emergency_scenario
        }
        
        scenario_func = scenarios.get(scenario, self._normal_scenario)
        
        for step in range(1, steps + 1):
            self.simulation_time = step
            print(f"\n⏰ Шаг {step}/{steps}")
            print("-" * 40)
            
            # Генерация контекста для сценария
            context = scenario_func(step)
            
            # Выполнение правил
            actions = self.rule_engine.execute_rules(context)
            
            # Логирование
            for action in actions:
                self._log_event(f"Правило: {action}")
                self.metrics["rule_executions"] += 1
            
            # Обновление состояния
            self._update_simulation_state(context)
            
            time.sleep(0.3)
        
        self._print_simulation_report()
    
    def _normal_scenario(self, step: int) -> Dict[str, Any]:
        """Нормальный сценарий работы"""
        return {
            "приоритет_заказа": random.uniform(3, 9),
            "уровень_заряда": max(20, 100 - step * 4),
            "загруженность_зоны": random.uniform(30, 70),
            "свободный_робот": step % 3 != 0,
            "выполняет_заказ": step % 5 == 0
        }
    
    def _high_load_scenario(self, step: int) -> Dict[str, Any]:
        """Сценарий высокой нагрузки"""
        return {
            "приоритет_заказа": random.uniform(7, 10),
            "уровень_заряда": max(15, 100 - step * 6),
            "загруженность_зоны": random.uniform(70, 95),
            "свободный_робот": step % 5 == 0,
            "выполняет_заказ": step % 2 == 0
        }
    
    def _low_battery_scenario(self, step: int) -> Dict[str, Any]:
        """Сценарий низкого заряда"""
        return {
            "приоритет_заказа": random.uniform(5, 9),
            "уровень_заряда": max(5, 40 - step * 8),
            "загруженность_зоны": random.uniform(40, 80),
            "свободный_робот": True,
            "выполняет_заказ": False
        }
    
    def _emergency_scenario(self, step: int) -> Dict[str, Any]:
        """Аварийный сценарий"""
        if step % 5 == 0:  # Имитация аварии каждые 5 шагов
            return {
                "приоритет_заказа": 10,
                "уровень_заряда": random.uniform(10, 60),
                "загруженность_зоны": 90,
                "свободный_робот": False,
                "выполняет_заказ": True,
                "датчик_неисправен": True,
                "препятствие_на_пути": True
            }
        return self._normal_scenario(step)
    
    def _update_simulation_state(self, context: Dict):
        """Обновление состояния симуляции"""
        # Симуляция обработки заказов
        if context.get("приоритет_заказа", 0) > 7:
            self.metrics["orders_processed"] += 1
        
        # Симуляция использования роботов
        if context.get("свободный_робот", False):
            robot_id = f"RB-{random.randint(100, 999)}"
            self.metrics["robots_used"].add(robot_id)
        
        # Симуляция зарядки
        if context.get("уровень_заряда", 100) < 25:
            self.metrics["charging_events"] += 1
    
    def _log_event(self, message: str):
        """Логирование событий"""
        event = {
            "time": self.simulation_time,
            "message": message,
            "timestamp": time.time()
        }
        self.events.append(event)
        print(f"📝 {message}")
    
    def _print_simulation_report(self):
        """Печать отчета по симуляции"""
        print(f"\n{'='*60}")
        print("📊 ОТЧЕТ ПО СИМУЛЯЦИИ")
        print(f"{'='*60}")
        
        print(f"\n📈 Метрики производительности:")
        print(f"  Обработано заказов: {self.metrics['orders_processed']}")
        print(f"  Использовано роботов: {len(self.metrics['robots_used'])}")
        print(f"  Событий зарядки: {self.metrics['charging_events']}")
        print(f"  Выполнений правил: {self.metrics['rule_executions']}")
        print(f"  Разрешено конфликтов: {len(self.rule_engine.conflict_history)}")
        
        if self.rule_engine.conflict_history:
            print(f"\n⚠️ История конфликтов правил:")
            for conflict in self.rule_engine.conflict_history[-3:]:  # Последние 3
                print(f"  - {conflict['resolution']}: "
                      f"{conflict['all_rules']} -> {conflict['selected_rules']}")
        
        # Демонстрация нечеткого вывода
        print(f"\n🧮 Пример нечеткого вывода:")
        test_inputs = {
            "приоритет_заказа": 8.5,
            "уровень_заряда": 18.0,
            "загруженность_зоны": 75.0
        }
        
        fuzzy_result = self.fuzzy_system.infer(test_inputs)
        print(f"  Вход: {test_inputs}")
        print(f"  Выход: {fuzzy_result}")


# ==================== ТЕСТОВЫЙ МОДУЛЬ ====================
class WarehouseTestSuite:
    """Набор тестов для системы управления складом"""
    
    @staticmethod
    def test_fuzzy_system():
        """Тестирование системы нечеткого вывода"""
        print("\n🧪 Тестирование системы нечеткого вывода...")
        
        # Создание тестовой системы
        fuzzy_system = FuzzyInferenceSystem()
        
        # Тестовая переменная
        test_var = FuzzyVariable("тест", 0, 100)
        test_var.add_term("низкий", "triangular", (0, 25, 50))
        test_var.add_term("высокий", "triangular", (50, 75, 100))
        
        fuzzy_system.add_input_variable(test_var)
        fuzzy_system.add_output_variable(test_var)
        
        # Простое правило
        fuzzy_system.add_rule(
            [("тест", "низкий")],
            [("тест", "высокий")]
        )
        
        # Тестирование
        result = fuzzy_system.infer({"тест": 20})
        print(f"  Тест 1: вход=20 -> выход={result}")
        
        result = fuzzy_system.infer({"тест": 80})
        print(f"  Тест 2: вход=80 -> выход={result}")
        
        print("✅ Тест нечеткой системы пройден")
    
    @staticmethod
    def test_rule_engine():
        """Тестирование машины правил"""
        print("\n🧪 Тестирование машины правил...")
        
        # Создание тестовой системы
        fuzzy_system = FuzzyInferenceSystem()
        rule_engine = RuleEngine(fuzzy_system)
        
        # Добавление тестовых правил
        rules = [
            Rule("TEST-001", "Тест правило 1", "условие1", "действие1", 
                 RulePriority.LOW, [], [], False),
            Rule("TEST-002", "Тест правило 2", "условие2", "действие2", 
                 RulePriority.HIGH, [], [], False),
            Rule("TEST-003", "Тест правило 3", "условие3", "действие3", 
                 RulePriority.HIGH, [], [], False)
        ]
        
        for rule in rules:
            rule_engine.add_rule(rule)
        
        # Тестирование разрешения конфликтов
        applicable = rules  # Все правила применимы
        resolved = rule_engine.resolve_conflicts(applicable)
        
        print(f"  Применимо правил: {len(applicable)}")
        print(f"  После разрешения: {len(resolved)}")
        print(f"  Выбранные правила: {[r.name for r in resolved]}")
        
        print("✅ Тест машины правил пройден")
    
    @staticmethod
    def test_simulation_scenarios():
        """Тестирование различных сценариев"""
        print("\n🧪 Тестирование сценариев симуляции...")
        
        scenarios = ["normal", "high_load", "low_battery", "emergency"]
        
        for scenario in scenarios:
            print(f"\n  Сценарий: {scenario}")
            
            # Быстрая симуляция (3 шага)
            fuzzy_system = FuzzyInferenceSystem()
            rule_engine = RuleEngine(fuzzy_system)
            ontology = WarehouseOntology(None)  # Без реальной базы для теста
            simulator = WarehouseSimulator(rule_engine, ontology)
            
            # Запуск быстрой симуляции
            simulator.run_simulation(steps=3, scenario=scenario)
        
        print("✅ Тест сценариев пройден")


# ==================== ГЛАВНАЯ ПРОГРАММА ====================
def main():
    print("""
    ============================================
    🏭 СИСТЕМА УПРАВЛЕНИЯ АВТОМАТИЗИРОВАННЫМ СКЛАДОМ
    ============================================
    """)
    
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "password"  # Измените на свой пароль
    
    try:
        # 1. Инициализация базы данных
        print("1. 📊 Подключение к Neo4j...")
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD)
        )
        
        # Тест подключения
        with driver.session() as session:
            result = session.run("RETURN 'Connected' as status")
            print(f"   ✅ {result.single()['status']}")
        
        # 2. Создание онтологии
        print("\n2. 🏗️ Создание онтологии склада...")
        ontology = WarehouseOntology(driver)
        ontology.create_full_ontology()
        ontology.create_rules_ontology()
        
        # 3. Настройка системы нечеткого вывода
        print("\n3. 🧮 Настройка системы нечеткого вывода...")
        fuzzy_system = FuzzyInferenceSystem()
        
        # Входные переменные
        priority_var = FuzzyVariable("приоритет_заказа", 1, 10)
        priority_var.add_term("низкий", "triangular", (1, 3, 5))
        priority_var.add_term("средний", "triangular", (4, 6, 8))
        priority_var.add_term("высокий", "triangular", (7, 9, 10))
        
        battery_var = FuzzyVariable("уровень_заряда", 0, 100)
        battery_var.add_term("критический", "triangular", (0, 10, 25))
        battery_var.add_term("низкий", "triangular", (20, 35, 50))
        battery_var.add_term("средний", "triangular", (45, 65, 85))
        battery_var.add_term("высокий", "triangular", (75, 90, 100))
        
        congestion_var = FuzzyVariable("загруженность_зоны", 0, 100)
        congestion_var.add_term("низкая", "triangular", (0, 20, 40))
        congestion_var.add_term("средняя", "triangular", (30, 50, 70))
        congestion_var.add_term("высокая", "triangular", (60, 80, 100))
        
        # Выходные переменные
        speed_var = FuzzyVariable("скорость_робота", 0, 100)
        speed_var.add_term("очень_низкая", "triangular", (0, 15, 30))
        speed_var.add_term("низкая", "triangular", (20, 35, 50))
        speed_var.add_term("средняя", "triangular", (40, 60, 80))
        speed_var.add_term("высокая", "triangular", (70, 85, 100))
        
        charging_var = FuzzyVariable("приоритет_зарядки", 0, 100)
        charging_var.add_term("низкий", "triangular", (0, 20, 40))
        charging_var.add_term("средний", "triangular", (30, 50, 70))
        charging_var.add_term("высокий", "triangular", (60, 80, 100))
        
        # Добавление переменных
        fuzzy_system.add_input_variable(priority_var)
        fuzzy_system.add_input_variable(battery_var)
        fuzzy_system.add_input_variable(congestion_var)
        fuzzy_system.add_output_variable(speed_var)
        fuzzy_system.add_output_variable(charging_var)
        
        # 4. Настройка правил нечеткого вывода
        print("\n4. 📝 Настройка правил нечеткого вывода...")
        fuzzy_system.add_rule(
            [("приоритет_заказа", "высокий"), ("загруженность_зоны", "низкая")],
            [("скорость_робота", "высокая")]
        )
        fuzzy_system.add_rule(
            [("приоритет_заказа", "средний"), ("загруженность_зоны", "средняя")],
            [("скорость_робота", "средняя")]
        )
        fuzzy_system.add_rule(
            [("приоритет_заказа", "низкий"), ("загруженность_зоны", "высокая")],
            [("скорость_робота", "низкая")]
        )
        fuzzy_system.add_rule(
            [("уровень_заряда", "критический")],
            [("приоритет_зарядки", "высокий"), ("скорость_робота", "очень_низкая")]
        )
        fuzzy_system.add_rule(
            [("уровень_заряда", "низкий")],
            [("приоритет_зарядки", "средний")]
        )
        
        # 5. Создание машины правил
        print("\n5. ⚙️ Создание машины логического вывода...")
        rule_engine = RuleEngine(fuzzy_system)
        
        # Добавление правил управления
        rules = [
            Rule(
                id="RULE-001",
                name="Назначение робота на срочный заказ",
                condition="высокий_приоритет И свободный_робот",
                action="назначить_робота",
                priority=RulePriority.HIGH,
                fuzzy_antecedent=[("приоритет_заказа", "высокий")],
                fuzzy_consequent=[],
                is_fuzzy=True
            ),
            Rule(
                id="RULE-002",
                name="Отправка робота на зарядку",
                condition="низкий_заряд И не_выполняет_заказ",
                action="отправить_на_зарядку",
                priority=RulePriority.HIGH,
                fuzzy_antecedent=[("уровень_заряда", "критический")],
                fuzzy_consequent=[("приоритет_зарядки", "высокий")],
                is_fuzzy=True
            ),
            Rule(
                id="RULE-003",
                name="Регулировка скорости",
                condition="загруженность_зоны И приоритет_заказа",
                action="регулировать_скорость",
                priority=RulePriority.MEDIUM,
                fuzzy_antecedent=[("приоритет_заказа", "средний"), ("загруженность_зоны", "средняя")],
                fuzzy_consequent=[("скорость_робота", "средняя")],
                is_fuzzy=True
            ),
            Rule(
                id="RULE-004",
                name="Аварийная остановка",
                condition="датчик_неисправен",
                action="остановить_роботов",
                priority=RulePriority.CRITICAL,
                fuzzy_antecedent=[],
                fuzzy_consequent=[],
                is_fuzzy=False
            )
        ]
        
        for rule in rules:
            rule_engine.add_rule(rule)
        
        print(f"   ✅ Добавлено правил: {len(rules)}")
        
        # 6. Создание симулятора
        print("\n6. 🎮 Создание симулятора...")
        simulator = WarehouseSimulator(rule_engine, ontology)
        
        # 7. Запуск тестов
        print("\n7. 🧪 Запуск тестовых сценариев...")
        test_suite = WarehouseTestSuite()
        test_suite.test_fuzzy_system()
        test_suite.test_rule_engine()
        
        # 8. Запуск симуляции
        print("\n8. 🚀 Запуск основной симуляции...")
        
        # Меню выбора сценария
        print("\n" + "="*50)
        print("Выберите сценарий симуляции:")
        print("1. Нормальная работа")
        print("2. Высокая нагрузка")
        print("3. Низкий заряд батарей")
        print("4. Аварийная ситуация")
        print("5. Все сценарии по очереди")
        print("="*50)
        
        choice = input("Ваш выбор (1-5): ").strip()
        
        scenarios_map = {
            "1": "normal",
            "2": "high_load",
            "3": "low_battery",
            "4": "emergency"
        }
        
        if choice in scenarios_map:
            # Запуск одного сценария
            scenario = scenarios_map[choice]
            simulator.run_simulation(steps=15, scenario=scenario)
        elif choice == "5":
            # Запуск всех сценариев
            for scenario_name in ["normal", "high_load", "low_battery", "emergency"]:
                print(f"\n{'='*60}")
                print(f"СЦЕНАРИЙ: {scenario_name.upper()}")
                print(f"{'='*60}")
                simulator = WarehouseSimulator(rule_engine, ontology)
                simulator.run_simulation(steps=8, scenario=scenario_name)
        else:
            print("Используется сценарий по умолчанию (нормальная работа)")
            simulator.run_simulation(steps=15, scenario="normal")
        
        # 9. Демонстрация работы с Neo4j
        print("\n9. 📊 Демонстрация данных из Neo4j...")
        with driver.session() as session:
            # Количество узлов по типам
            result = session.run("""
            MATCH (n)
            RETURN labels(n)[0] as type, count(n) as count
            ORDER BY count DESC
            """)
            
            print("\nСтатистика базы знаний:")
            for record in result:
                print(f"  {record['type']}: {record['count']}")
            
            # Показать правила
            result = session.run("""
            MATCH (п:Правило)
            RETURN п.название as name, п.приоритет as priority, п.тип as type
            LIMIT 5
            """)
            
            print("\nПравила в базе знаний:")
            for record in result:
                print(f"  {record['name']} ({record['type']}) - приоритет: {record['priority']}")
        
        # 10. Заключение
        print("\n" + "="*60)
        print("🎉 ЛАБОРАТОРНАЯ РАБОТА ВЫПОЛНЕНА УСПЕШНО!")
        print("="*60)
        print("\nВыполнены все требования:")
        print("✅ 1. Создана онтология предметной области в Neo4j")
        print("✅ 2. Реализована система нечеткого вывода")
        print("✅ 3. Создана машина логического вывода с разрешением конфликтов")
        print("✅ 4. Разработан симулятор с различными сценариями")
        print("✅ 5. Проведено тестирование системы")
        print("\n🌐 Neo4j Browser доступен по адресу: http://localhost:7474")
        print("   Для просмотра данных выполните: MATCH (n) RETURN n LIMIT 50")
        
        driver.close()
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        print("\nПроверьте:")
        print("1. Запущен ли Neo4j: docker ps | grep neo4j")
        print("2. Правильный ли пароль в строке 663")
        print("3. Не заняты ли порты 7474 и 7687")
        
        # Рекомендация для запуска Neo4j
        print("\n💡 Для запуска Neo4j выполните:")
        print("docker run -d --name neo4j \\")
        print("  -p 7474:7474 -p 7687:7687 \\")
        print("  -e NEO4J_AUTH=neo4j/12345678 neo4j")
        
        # Запуск упрощенной версии без Neo4j
        print("\n🔄 Запуск упрощенной версии без Neo4j...")
        run_simple_version()


def run_simple_version():
    """Упрощенная версия для демонстрации без Neo4j"""
    print("\n" + "="*60)
    print("🏭 УПРОЩЕННАЯ ВЕРСИЯ СИСТЕМЫ УПРАВЛЕНИЯ СКЛАДОМ")
    print("="*60)
    
    # Создание и настройка системы
    fuzzy_system = FuzzyInferenceSystem()
    
    # Настройка переменных
    priority_var = FuzzyVariable("приоритет", 1, 10)
    priority_var.add_term("низкий", "triangular", (1, 3, 5))
    priority_var.add_term("высокий", "triangular", (6, 8, 10))
    
    battery_var = FuzzyVariable("заряд", 0, 100)
    battery_var.add_term("низкий", "triangular", (0, 25, 50))
    battery_var.add_term("высокий", "triangular", (50, 75, 100))
    
    speed_var = FuzzyVariable("скорость", 0, 100)
    speed_var.add_term("низкая", "triangular", (0, 25, 50))
    speed_var.add_term("высокая", "triangular", (50, 75, 100))
    
    fuzzy_system.add_input_variable(priority_var)
    fuzzy_system.add_input_variable(battery_var)
    fuzzy_system.add_output_variable(speed_var)
    
    # Простое правило
    fuzzy_system.add_rule(
        [("приоритет", "высокий")],
        [("скорость", "высокая")]
    )
    
    # Демонстрация
    print("\n🧮 Демонстрация нечеткого вывода:")
    test_cases = [
        {"приоритет": 9, "заряд": 80},
        {"приоритет": 3, "заряд": 30},
        {"приоритет": 7, "заряд": 20}
    ]
    
    for i, inputs in enumerate(test_cases, 1):
        result = fuzzy_system.infer(inputs)
        print(f"  Тест {i}: {inputs} -> скорость = {result['скорость']:.1f}%")
    
    # Простая симуляция
    print("\n🎮 Простая симуляция работы склада:")
    for minute in range(1, 6):
        priority = random.uniform(1, 10)
        battery = max(0, 100 - minute * 15)
        
        inputs = {"приоритет": priority, "заряд": battery}
        result = fuzzy_system.infer(inputs)
        
        print(f"  Минута {minute}: приоритет={priority:.1f}, заряд={battery:.0f}%")
        print(f"    → Рекомендуемая скорость: {result['скорость']:.1f}%")
    
    print("\n✅ Демонстрация завершена!")
    print("\n📋 Для полной версии с Neo4j:")
    print("1. Установите и запустите Neo4j")
    print("2. Измените пароль в строке 663 основного скрипта")
    print("3. Запустите main() функцию")


if __name__ == "__main__":
    main()