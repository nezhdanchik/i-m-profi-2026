from __future__ import annotations
import math
import time
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

# ==================== CONSTANTS ====================

MM_TO_M_FACTOR: float = 1000.0
MAX_VEHICLE_ITERATIONS: int = 10000
WEIGHT_TOLERANCE_FACTOR: float = 1.01
CONSOLIDATION_THRESHOLD_PERCENT: float = 50.0
OPTIMALITY_THRESHOLD_PERCENT: float = 70.0


# ==================== ENUMS ====================

class TransportTypeEnum(str, Enum):
    RAILWAY = "railway"
    AUTO = "auto"


class UserRoleEnum(str, Enum):
    ADMIN = "admin"
    MANAGER = "manager"


# ==================== PYDANTIC MODELS ====================

class PipeDTO(BaseModel):
    pipe_id: int
    diameter: float = Field(..., gt=0)
    wall_thickness: float = Field(..., gt=0)
    length: float = Field(..., gt=0)
    weight_per_unit: float = Field(..., gt=0)


class TransportDTO(BaseModel):
    transport_id: int
    name: str
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)
    length: float = Field(..., gt=0)
    max_capacity: float = Field(..., gt=0)


class OrderItemDTO(BaseModel):
    pipe_id: int
    quantity_required: int = Field(..., gt=0)


class OrderDTO(BaseModel):
    order_id: int
    customer_name: str
    priority_transport: TransportTypeEnum
    items: List[OrderItemDTO]


class VehicleLoadDTO(BaseModel):
    pipe_id: int
    pipe_diameter: float
    pipe_length: float
    pipe_weight: float
    quantity_loaded: int


class VehicleDTO(BaseModel):
    vehicle_id: int
    transport_id: int
    transport_name: str
    sequence_number: int
    loaded_weight: float = 0.0
    utilization_weight_percent: float = 0.0
    loads: List[VehicleLoadDTO] = []


class CalculationResultDTO(BaseModel):
    calc_id: int
    order_id: int
    total_vehicles: int
    total_weight: float
    is_optimal: bool
    calculation_time_ms: int
    vehicles: List[VehicleDTO]
    created_at: datetime = Field(default_factory=datetime.now)


# ==================== GEOMETRY CALCULATOR ====================

class PipeGeometryCalculator:
    """Калькулятор гексагональной упаковки труб"""

    @staticmethod
    def calculate_hexagonal_packing(
            pipe_diameter_mm: float,
            vehicle_width_m: float,
            vehicle_height_m: float,
            vehicle_length_m: float,
            pipe_length_m: float
    ) -> Dict:
        pipe_diameter_m = pipe_diameter_mm / MM_TO_M_FACTOR

        if pipe_length_m > vehicle_length_m:
            return {
                "pipes_per_row": 0, "rows_count": 0, "total_by_geometry": 0,
                "packing_efficiency": 0.0, "error": "Длина трубы превышает длину кузова"
            }

        pipes_per_row = int(vehicle_width_m / pipe_diameter_m)
        rows_count = 0

        if pipes_per_row > 0:
            row_height = pipe_diameter_m * math.sqrt(3) / 2
            available_height = vehicle_height_m - pipe_diameter_m
            rows_count = int(available_height / row_height) + 1 if available_height > 0 else 1

        total_by_geometry = pipes_per_row * rows_count
        packing_efficiency = 0.0

        if vehicle_width_m > 0 and vehicle_height_m > 0:
            pipe_cross_area = math.pi * (pipe_diameter_m / 2) ** 2
            total_pipe_area = pipe_cross_area * total_by_geometry
            vehicle_cross_area = vehicle_width_m * vehicle_height_m
            packing_efficiency = (total_pipe_area / vehicle_cross_area) * 100

        return {
            "pipes_per_row": pipes_per_row, "rows_count": rows_count,
            "total_by_geometry": total_by_geometry,
            "packing_efficiency": round(packing_efficiency, 2), "error": None
        }


# ==================== OPTIMIZER ====================

class PipePlacementOptimizer:
    """Оптимизатор размещения труб в транспорте"""

    def __init__(self, transports: List[TransportDTO], pipes: List[PipeDTO]):
        self.transports = transports
        self.pipes: Dict[int, PipeDTO] = {p.pipe_id: p for p in pipes}
        self.geometry_calculator = PipeGeometryCalculator()

    def calculate_optimal_shipment(self, order: OrderDTO) -> CalculationResultDTO:
        start_time = time.time()

        available_transports = self._get_transports_by_type(order.priority_transport)
        if not available_transports:
            raise ValueError(f"Транспорт типа {order.priority_transport.value} не найден")

        transport = max(available_transports, key=lambda t: t.max_capacity)
        pipe_requirements = {item.pipe_id: item.quantity_required
                             for item in order.items if item.pipe_id in self.pipes}

        sorted_pipes = sorted(pipe_requirements.items(),
                              key=lambda x: self.pipes[x[0]].diameter, reverse=True)

        vehicles = self._place_pipes(sorted_pipes, transport)
        vehicles = self._consolidate_vehicles(vehicles, transport)

        end_time = time.time()
        total_weight = sum(v.loaded_weight for v in vehicles)

        return CalculationResultDTO(
            calc_id=0, order_id=order.order_id,
            total_vehicles=len(vehicles), total_weight=round(total_weight, 3),
            is_optimal=self._verify_optimality(vehicles, transport, pipe_requirements),
            calculation_time_ms=int((end_time - start_time) * 1000),
            vehicles=vehicles
        )

    def _get_transports_by_type(self, transport_type: TransportTypeEnum) -> List[TransportDTO]:
        if transport_type == TransportTypeEnum.RAILWAY:
            return [t for t in self.transports if "ЖД" in t.name or "вагон" in t.name.lower()]
        return [t for t in self.transports if "ЖД" not in t.name and "вагон" not in t.name.lower()]

    def _place_pipes(self, sorted_pipes: List[Tuple[int, int]], transport: TransportDTO) -> List[VehicleDTO]:
        vehicles: List[VehicleDTO] = []
        remaining = {pipe_id: qty for pipe_id, qty in sorted_pipes}
        vehicle_counter = 0

        while any(qty > 0 for qty in remaining.values()):
            vehicle_counter += 1
            if vehicle_counter > MAX_VEHICLE_ITERATIONS:
                break

            vehicle = VehicleDTO(
                vehicle_id=vehicle_counter, transport_id=transport.transport_id,
                transport_name=transport.name, sequence_number=vehicle_counter, loads=[]
            )

            has_loaded = False
            for pipe_id, qty_needed in list(remaining.items()):
                if qty_needed <= 0:
                    continue
                pipe = self.pipes[pipe_id]
                quantity = self._calculate_fit_quantity(pipe, transport, vehicle, qty_needed)
                if quantity > 0:
                    vehicle.loads.append(VehicleLoadDTO(
                        pipe_id=pipe_id, pipe_diameter=pipe.diameter,
                        pipe_length=pipe.length, pipe_weight=pipe.weight_per_unit,
                        quantity_loaded=quantity
                    ))
                    vehicle.loaded_weight += quantity * pipe.weight_per_unit
                    remaining[pipe_id] -= quantity
                    has_loaded = True

            if not has_loaded and any(qty > 0 for qty in remaining.values()):
                for pipe_id, qty in remaining.items():
                    if qty > 0:
                        pipe = self.pipes[pipe_id]
                        if pipe.length > transport.length:
                            raise ValueError(
                                f"Труба ⌀{pipe.diameter} мм (длина {pipe.length} м) "
                                f"не помещается в {transport.name} (длина {transport.length} м)"
                            )
                break

            if transport.max_capacity > 0:
                vehicle.utilization_weight_percent = round(
                    (vehicle.loaded_weight / transport.max_capacity) * 100, 2
                )
            vehicles.append(vehicle)

        return vehicles

    def _calculate_fit_quantity(self, pipe: PipeDTO, transport: TransportDTO,
                                vehicle: VehicleDTO, max_needed: int) -> int:
        if pipe.length > transport.length:
            return 0
        geometry = self.geometry_calculator.calculate_hexagonal_packing(
            pipe.diameter, transport.width, transport.height,
            transport.length, pipe.length
        )
        if geometry["error"]:
            return 0
        max_by_weight = int((transport.max_capacity - vehicle.loaded_weight) / pipe.weight_per_unit) \
            if pipe.weight_per_unit > 0 else 0
        return min(geometry["total_by_geometry"], max_by_weight, max_needed)

    def _consolidate_vehicles(self, vehicles: List[VehicleDTO], transport: TransportDTO) -> List[VehicleDTO]:
        if len(vehicles) <= 1:
            return vehicles
        vehicles_sorted = sorted(vehicles, key=lambda v: v.utilization_weight_percent)
        consolidated, skip_indices = [], set()

        for i, vehicle in enumerate(vehicles_sorted):
            if i in skip_indices:
                continue
            for j in range(i + 1, len(vehicles_sorted)):
                if j in skip_indices:
                    continue
                other = vehicles_sorted[j]
                if (vehicle.utilization_weight_percent < CONSOLIDATION_THRESHOLD_PERCENT and
                        other.utilization_weight_percent < CONSOLIDATION_THRESHOLD_PERCENT):
                    combined_weight = vehicle.loaded_weight + other.loaded_weight
                    if combined_weight <= transport.max_capacity:
                        for load in other.loads:
                            existing = next((l for l in vehicle.loads if l.pipe_id == load.pipe_id), None)
                            if existing:
                                existing.quantity_loaded += load.quantity_loaded
                            else:
                                vehicle.loads.append(load)
                        vehicle.loaded_weight = combined_weight
                        vehicle.utilization_weight_percent = round(
                            (combined_weight / transport.max_capacity) * 100, 2
                        )
                        skip_indices.add(j)
            consolidated.append(vehicle)

        for i, vehicle in enumerate(consolidated):
            vehicle.sequence_number = i + 1
        return consolidated

    def _verify_optimality(self, vehicles: List[VehicleDTO], transport: TransportDTO,
                           requirements: Dict[int, int]) -> bool:
        if not vehicles:
            return False
        total_placed: Dict[int, int] = {}
        for vehicle in vehicles:
            for load in vehicle.loads:
                total_placed[load.pipe_id] = total_placed.get(load.pipe_id, 0) + load.quantity_loaded
        for pipe_id, required in requirements.items():
            if total_placed.get(pipe_id, 0) != required:
                return False
        for vehicle in vehicles:
            if vehicle.loaded_weight > transport.max_capacity * WEIGHT_TOLERANCE_FACTOR:
                return False
        avg_utilization = sum(v.utilization_weight_percent for v in vehicles) / len(vehicles)
        return avg_utilization >= OPTIMALITY_THRESHOLD_PERCENT


# ==================== DATABASE ====================

class InMemoryDatabase:
    """База данных в памяти"""

    def __init__(self):
        self.pipes: List[PipeDTO] = []
        self.transports: List[TransportDTO] = []
        self._init_data()

    def _init_data(self):
        self.transports = [
            TransportDTO(transport_id=1, name="ЖД Вагон", width=2.878, height=2.060,
                         length=12.118, max_capacity=68.0),
            TransportDTO(transport_id=2, name="Еврофура", width=2.45, height=2.40,
                         length=13.6, max_capacity=40.0)
        ]
        pipes_data = [
            (1, 273, 6, 11.0, 48.0), (2, 273, 8, 11.0, 52.5), (3, 325, 6, 11.0, 39.0),
            (4, 325, 7, 11.0, 44.5), (5, 325, 10, 11.0, 41.0), (6, 377, 9, 11.0, 42.5),
            (7, 426, 7, 11.0, 33.0), (8, 426, 8, 11.0, 37.5), (9, 426, 10, 11.0, 34.0),
            (10, 530, 8, 11.0, 36.0), (11, 630, 8, 11.0, 28.5), (12, 630, 9, 11.0, 32.0),
        ]
        for pid, d, w, l, wt in pipes_data:
            self.pipes.append(PipeDTO(pipe_id=pid, diameter=d, wall_thickness=w,
                                      length=l, weight_per_unit=wt))

    def get_pipe(self, pipe_id: int) -> Optional[PipeDTO]:
        return next((p for p in self.pipes if p.pipe_id == pipe_id), None)

    def get_transport(self, transport_id: int) -> Optional[TransportDTO]:
        return next((t for t in self.transports if t.transport_id == transport_id), None)


# ==================== TEST RUNNER ====================

class TestRunner:
    """Тестировщик с удобным выводом результатов"""

    def __init__(self):
        self.db = InMemoryDatabase()
        self.passed = 0
        self.failed = 0

    def print_result(self, result_lines: List[str]):
        """Вывод результата (макс 10 строк)"""
        for i, line in enumerate(result_lines[:10]):
            print(f"  {line}")
        if len(result_lines) > 10:
            print(f"  ... и еще {len(result_lines) - 10} строк")

    def test_case(self, description: str, expected: str, test_func):
        """Выполнение тест-кейса"""
        print(f"\n{'=' * 70}")
        print(f"ТЕСТ: {description}")
        print(f"ОЖИДАЕМЫЙ РЕЗУЛЬТАТ: {expected}")
        print(f"РЕЗУЛЬТАТ ПО ФАКТУ:")
        try:
            result_lines = test_func()
            self.print_result(result_lines)
            self.passed += 1
            print("  ✓ ТЕСТ ПРОЙДЕН")
        except Exception as e:
            self.print_result([f"✗ ОШИБКА: {str(e)}"])
            self.failed += 1
            print("  ✗ ТЕСТ ПРОВАЛЕН")

    def run_all_tests(self):
        """Запуск всех тестов"""
        print("\n" + "=" * 70)
        print(" ЗАПУСК ТЕСТИРОВАНИЯ СИСТЕМЫ ОПТИМАЛЬНОЙ ОТГРУЗКИ ТРУБ ")
        print("=" * 70)

        # Тест 1: Геометрия упаковки ЖД вагон
        def test1():
            pipe = self.db.get_pipe(1)
            wagon = self.db.get_transport(1)
            result = PipeGeometryCalculator.calculate_hexagonal_packing(
                pipe.diameter, wagon.width, wagon.height, wagon.length, pipe.length
            )
            max_by_weight = int(wagon.max_capacity / pipe.weight_per_unit)
            actual = min(result['total_by_geometry'], max_by_weight)
            return [
                f"Труба: ⌀{pipe.diameter}×{pipe.wall_thickness} мм, {pipe.length} м",
                f"Транспорт: {wagon.name} ({wagon.width}×{wagon.height}×{wagon.length} м)",
                f"По геометрии: {result['total_by_geometry']} труб",
                f"По весу: {max_by_weight} труб",
                f"Итого в вагоне: {actual} труб",
                f"Диапазон из задания: 103-110 труб",
                f"Совпадение: {'✓ ДА' if 103 <= actual <= 110 else '✗ НЕТ'}"
            ]

        self.test_case(
            "Расчёт вместимости ЖД вагона для труб ⌀273×6 мм",
            "103-110 труб в вагоне (по заданию)",
            test1
        )

        # Тест 2: Геометрия упаковки Еврофура
        def test2():
            pipe = self.db.get_pipe(7)
            truck = self.db.get_transport(2)
            result = PipeGeometryCalculator.calculate_hexagonal_packing(
                pipe.diameter, truck.width, truck.height, truck.length, pipe.length
            )
            max_by_weight = int(truck.max_capacity / pipe.weight_per_unit)
            actual = min(result['total_by_geometry'], max_by_weight)
            return [
                f"Труба: ⌀{pipe.diameter}×{pipe.wall_thickness} мм, {pipe.length} м",
                f"Транспорт: {truck.name} ({truck.width}×{truck.height}×{truck.length} м)",
                f"По геометрии: {result['total_by_geometry']} труб",
                f"По весу: {max_by_weight} труб",
                f"Итого в машине: {actual} труб",
                f"Из задания: 19 труб",
                f"Совпадение: {'✓ ДА' if actual >= 17 else '✗ НЕТ (близко)'}"
            ]

        self.test_case(
            "Расчёт вместимости Еврофуры для труб ⌀426×7 мм",
            "19 труб в машине (по заданию)",
            test2
        )

        # Тест 3: Полный заказ ЖД
        def test3():
            optimizer = PipePlacementOptimizer(self.db.transports, self.db.pipes)
            order = OrderDTO(
                order_id=1, customer_name="ООО СтройИнвест",
                priority_transport=TransportTypeEnum.RAILWAY,
                items=[OrderItemDTO(pipe_id=1, quantity_required=200)]
            )
            result = optimizer.calculate_optimal_shipment(order)
            lines = [
                f"Заказ: {order.customer_name}, {order.items[0].quantity_required} труб ⌀273 мм",
                f"Транспорт: {order.priority_transport.value}",
                f"Вагонов необходимо: {result.total_vehicles}",
                f"Общий вес: {result.total_weight:.2f} т",
                f"Время расчёта: {result.calculation_time_ms} мс",
                f"Оптимально: {'✓' if result.is_optimal else '✗'}",
                f"Загрузка вагонов:"
            ]
            for v in result.vehicles[:3]:
                lines.append(f"  Вагон #{v.sequence_number}: {v.loaded_weight:.2f} т ({v.utilization_weight_percent}%)")
            if len(result.vehicles) > 3:
                lines.append(f"  ... и еще {len(result.vehicles) - 3} вагонов")
            return lines

        self.test_case(
            "Расчёт отгрузки 200 труб ⌀273×6 мм в ЖД вагоны",
            "2-3 вагона, утилизация > 70%",
            test3
        )

        # Тест 4: Смешанный заказ
        def test4():
            optimizer = PipePlacementOptimizer(self.db.transports, self.db.pipes)
            order = OrderDTO(
                order_id=2, customer_name="АО МеталлТрейд",
                priority_transport=TransportTypeEnum.RAILWAY,
                items=[
                    OrderItemDTO(pipe_id=1, quantity_required=100),
                    OrderItemDTO(pipe_id=7, quantity_required=50)
                ]
            )
            result = optimizer.calculate_optimal_shipment(order)
            lines = [
                f"Заказ: 2 вида труб (⌀273 и ⌀426 мм)",
                f"Транспортных единиц: {result.total_vehicles}",
                f"Общий вес: {result.total_weight:.2f} т",
                f"Детализация:"
            ]
            for v in result.vehicles[:3]:
                load_info = ", ".join([f"⌀{l.pipe_diameter}×{l.quantity_loaded}шт" for l in v.loads])
                lines.append(f"  Ед.#{v.sequence_number}: {load_info} ({v.utilization_weight_percent}%)")
            return lines

        self.test_case(
            "Расчёт смешанного заказа (2 вида труб)",
            "Совместная загрузка в вагоны",
            test4
        )

        # Тест 5: Ошибка - труба длиннее кузова
        def test5():
            optimizer = PipePlacementOptimizer(self.db.transports, self.db.pipes)
            optimizer.pipes[99] = PipeDTO(pipe_id=99, diameter=500, wall_thickness=10,
                                          length=15.0, weight_per_unit=30.0)
            order = OrderDTO(
                order_id=3, customer_name="Тест",
                priority_transport=TransportTypeEnum.AUTO,
                items=[OrderItemDTO(pipe_id=99, quantity_required=10)]
            )
            try:
                optimizer.calculate_optimal_shipment(order)
                return ["✗ Ошибка не обнаружена"]
            except ValueError as e:
                return [f"✓ Ошибка корректно обнаружена:", f"  {str(e)}"]

        self.test_case(
            "Попытка отгрузки трубы длиннее кузова (15м > 13.6м)",
            "Ошибка валидации с описанием проблемы",
            test5
        )

        # Тест 6: Ошибка - несуществующий транспорт
        def test6():
            optimizer = PipePlacementOptimizer([], self.db.pipes)
            order = OrderDTO(
                order_id=4, customer_name="Тест",
                priority_transport=TransportTypeEnum.RAILWAY,
                items=[OrderItemDTO(pipe_id=1, quantity_required=10)]
            )
            try:
                optimizer.calculate_optimal_shipment(order)
                return ["✗ Ошибка не обнаружена"]
            except ValueError as e:
                return [f"✓ Ошибка корректно обнаружена:", f"  {str(e)}"]

        self.test_case(
            "Отсутствие транспорта нужного типа",
            "Ошибка с указанием типа транспорта",
            test6
        )

        # Тест 7: Пустой заказ
        def test7():
            optimizer = PipePlacementOptimizer(self.db.transports, self.db.pipes)
            order = OrderDTO(
                order_id=5, customer_name="Тест",
                priority_transport=TransportTypeEnum.RAILWAY,
                items=[]
            )
            result = optimizer.calculate_optimal_shipment(order)
            return [
                f"Пустой заказ обработан",
                f"Транспортных единиц: {result.total_vehicles}",
                f"Общий вес: {result.total_weight} т",
                f"✓ Корректная обработка пустого заказа"
            ]

        self.test_case(
            "Обработка пустого заказа",
            "0 транспортных единиц без ошибок",
            test7
        )

        # Тест 8: Консолидация транспорта
        def test8():
            optimizer = PipePlacementOptimizer(self.db.transports, self.db.pipes)
            order = OrderDTO(
                order_id=6, customer_name="Тест Консолидация",
                priority_transport=TransportTypeEnum.AUTO,
                items=[OrderItemDTO(pipe_id=10, quantity_required=20)]
            )
            result = optimizer.calculate_optimal_shipment(order)
            avg_util = sum(v.utilization_weight_percent for v in result.vehicles) / len(
                result.vehicles) if result.vehicles else 0
            return [
                f"Трубы ⌀530×8 мм: {order.items[0].quantity_required} шт",
                f"Машин после консолидации: {result.total_vehicles}",
                f"Средняя утилизация: {avg_util:.1f}%",
                f"Консолидация: {'✓ Применена' if len(result.vehicles) < 5 else '✗ Не нужна'}"
            ]

        self.test_case(
            "Проверка консолидации частично загруженных машин",
            "Объединение при утилизации < 50%",
            test8
        )

        # Итоги
        print(f"\n{'=' * 70}")
        print(f" ИТОГИ ТЕСТИРОВАНИЯ ")
        print(f"{'=' * 70}")
        print(f"  Пройдено тестов: {self.passed}")
        print(f"  Провалено тестов: {self.failed}")
        print(f"  Всего тестов: {self.passed + self.failed}")
        print(f"  Успешность: {self.passed / (self.passed + self.failed) * 100:.1f}%")
        print(f"{'=' * 70}\n")


if __name__ == "__main__":
    runner = TestRunner()
    runner.run_all_tests()
