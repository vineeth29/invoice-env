"""
Synthetic Invoice Generator.

Generates invoices with configurable difficulty levels:
- Task 1 (Basic): Valid invoices for total verification
- Task 2 (Error Detection): Invoices with seeded calculation errors
- Task 3 (Anomaly Detection): Invoices with fraud/anomaly patterns

Uses seeded randomness for full reproducibility.
"""

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# Product catalog (realistic items for invoice generation)
# =============================================================================

PRODUCT_CATALOG = [
    {"name": "Office Paper (A4, 500 sheets)", "base_price": 8.99, "category": "supplies"},
    {"name": "Ballpoint Pens (12-pack)", "base_price": 5.49, "category": "supplies"},
    {"name": "Wireless Mouse", "base_price": 24.99, "category": "electronics"},
    {"name": "USB-C Hub (4-port)", "base_price": 34.99, "category": "electronics"},
    {"name": "Desk Lamp LED", "base_price": 42.50, "category": "furniture"},
    {"name": "Ergonomic Chair", "base_price": 299.99, "category": "furniture"},
    {"name": "Monitor Stand", "base_price": 49.99, "category": "furniture"},
    {"name": "Whiteboard Markers (8-pack)", "base_price": 12.99, "category": "supplies"},
    {"name": "External SSD 1TB", "base_price": 89.99, "category": "electronics"},
    {"name": "Webcam HD 1080p", "base_price": 59.99, "category": "electronics"},
    {"name": "Sticky Notes (6-pack)", "base_price": 4.99, "category": "supplies"},
    {"name": "Printer Ink Cartridge", "base_price": 28.99, "category": "supplies"},
    {"name": "Cable Management Kit", "base_price": 15.99, "category": "accessories"},
    {"name": "Noise-Cancelling Headphones", "base_price": 149.99, "category": "electronics"},
    {"name": "Standing Desk Converter", "base_price": 199.99, "category": "furniture"},
    {"name": "File Cabinet (3-drawer)", "base_price": 129.99, "category": "furniture"},
    {"name": "Surge Protector (6-outlet)", "base_price": 19.99, "category": "electronics"},
    {"name": "Keyboard (Mechanical)", "base_price": 79.99, "category": "electronics"},
    {"name": "Document Scanner", "base_price": 249.99, "category": "electronics"},
    {"name": "Stapler Heavy Duty", "base_price": 18.99, "category": "supplies"},
]

VENDOR_NAMES = [
    "TechSupply Co.", "OfficeMax Solutions", "QuickShip Industries",
    "Global Office Depot", "PrimeTech Distributors", "Apex Supply Chain",
    "ValuePro Wholesale", "FreshStart Office", "MetroTech Supplies",
    "Summit Business Goods",
]

NORMAL_TAX_RATES = [5.0, 6.0, 7.0, 7.5, 8.0, 8.25, 8.5, 9.0, 10.0]


@dataclass
class GeneratedInvoice:
    """Result of invoice generation with ground truth."""

    invoice_id: str
    vendor_name: str
    items: List[Dict[str, Any]]
    tax_percent: float
    total_given: float  # What the invoice claims

    # Ground truth
    true_subtotal: float
    true_tax: float
    true_total: float

    # What errors/anomalies were seeded
    seeded_errors: List[str] = field(default_factory=list)
    seeded_anomalies: List[str] = field(default_factory=list)

    # Detailed info for grading
    error_details: Dict[str, Any] = field(default_factory=dict)
    anomaly_details: Dict[str, Any] = field(default_factory=dict)


class InvoiceGenerator:
    """Generates synthetic invoices with configurable difficulty."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self._invoice_counter = 0

    def _next_invoice_id(self) -> str:
        self._invoice_counter += 1
        return f"INV-{self._invoice_counter:06d}"

    def _pick_items(self, count: int) -> List[Dict[str, Any]]:
        """Select random items with slight price variation."""
        selected = self.rng.sample(PRODUCT_CATALOG, min(count, len(PRODUCT_CATALOG)))
        items = []
        for product in selected:
            # Add natural price variation (±15%)
            price_var = self.rng.uniform(0.85, 1.15)
            unit_price = round(product["base_price"] * price_var, 2)
            quantity = self.rng.randint(1, 10)
            items.append({
                "name": product["name"],
                "quantity": quantity,
                "unit_price": unit_price,
                "description": f"{product['category']} item",
            })
        return items

    def _compute_correct_totals(
        self, items: List[Dict[str, Any]], tax_percent: float
    ) -> Tuple[float, float, float]:
        """Compute ground truth subtotal, tax, total."""
        subtotal = sum(
            item["quantity"] * item["unit_price"] for item in items
        )
        subtotal = round(subtotal, 2)
        tax = round(subtotal * tax_percent / 100, 2)
        total = round(subtotal + tax, 2)
        return subtotal, tax, total

    # =========================================================================
    # Task 1: Basic Validation — Clean invoices
    # =========================================================================

    def generate_basic(self) -> GeneratedInvoice:
        """Generate a valid invoice for basic total verification."""
        num_items = self.rng.randint(3, 8)
        items = self._pick_items(num_items)
        tax_percent = self.rng.choice(NORMAL_TAX_RATES)

        subtotal, tax, total = self._compute_correct_totals(items, tax_percent)

        return GeneratedInvoice(
            invoice_id=self._next_invoice_id(),
            vendor_name=self.rng.choice(VENDOR_NAMES),
            items=items,
            tax_percent=tax_percent,
            total_given=total,  # Correct total for validation
            true_subtotal=subtotal,
            true_tax=tax,
            true_total=total,
            seeded_errors=[],
            seeded_anomalies=[],
        )

    # =========================================================================
    # Task 2: Error Detection — Invoices with calculation errors
    # =========================================================================

    def generate_with_errors(self) -> GeneratedInvoice:
        """Generate an invoice with 1-3 seeded calculation errors."""
        num_items = self.rng.randint(4, 8)
        items = self._pick_items(num_items)
        tax_percent = self.rng.choice(NORMAL_TAX_RATES)

        # Compute correct values first
        subtotal, tax, total = self._compute_correct_totals(items, tax_percent)

        # Decide how many errors to seed (1-3)
        error_pool = ["subtotal_error", "tax_mismatch", "total_error", "quantity_price_swap"]
        num_errors = self.rng.randint(1, min(3, len(error_pool)))
        selected_errors = self.rng.sample(error_pool, num_errors)

        error_details = {}
        claimed_subtotal = subtotal
        claimed_tax = tax
        claimed_total = total

        for error in selected_errors:
            if error == "subtotal_error":
                # Make the displayed subtotal wrong (off by 5-25%)
                factor = self.rng.uniform(1.05, 1.25)
                if self.rng.random() < 0.5:
                    factor = 1 / factor
                claimed_subtotal = round(subtotal * factor, 2)
                error_details["subtotal_error"] = {
                    "correct": subtotal,
                    "claimed": claimed_subtotal,
                }

            elif error == "tax_mismatch":
                # Apply a different tax rate than stated
                wrong_rate = tax_percent + self.rng.uniform(2, 8)
                claimed_tax = round(subtotal * wrong_rate / 100, 2)
                error_details["tax_mismatch"] = {
                    "stated_rate": tax_percent,
                    "effective_rate": wrong_rate,
                    "correct_tax": tax,
                    "claimed_tax": claimed_tax,
                }

            elif error == "total_error":
                # Make total inconsistent with subtotal + tax
                offset = self.rng.uniform(5, 50)
                if self.rng.random() < 0.5:
                    offset = -offset
                claimed_total = round(subtotal + tax + offset, 2)
                error_details["total_error"] = {
                    "correct_total": total,
                    "claimed_total": claimed_total,
                }

            elif error == "quantity_price_swap":
                # Swap quantity and price on one item
                idx = self.rng.randint(0, len(items) - 1)
                original_qty = items[idx]["quantity"]
                original_price = items[idx]["unit_price"]
                items[idx]["quantity"] = int(original_price)
                items[idx]["unit_price"] = float(original_qty)
                error_details["quantity_price_swap"] = {
                    "item_index": idx,
                    "item_name": items[idx]["name"],
                    "original_qty": original_qty,
                    "original_price": original_price,
                }

        # If total wasn't explicitly errored, make it match the (possibly wrong) components
        if "total_error" not in selected_errors:
            claimed_total = round(
                (claimed_subtotal if "subtotal_error" in selected_errors else subtotal)
                + (claimed_tax if "tax_mismatch" in selected_errors else tax),
                2,
            )

        return GeneratedInvoice(
            invoice_id=self._next_invoice_id(),
            vendor_name=self.rng.choice(VENDOR_NAMES),
            items=items,
            tax_percent=tax_percent,
            total_given=claimed_total,
            true_subtotal=subtotal,
            true_tax=tax,
            true_total=total,
            seeded_errors=selected_errors,
            seeded_anomalies=[],
            error_details=error_details,
        )

    # =========================================================================
    # Task 3: Anomaly Detection — Invoices with fraud patterns
    # =========================================================================

    def generate_with_anomalies(self) -> GeneratedInvoice:
        """Generate an invoice with 1-3 fraud/anomaly patterns."""
        num_items = self.rng.randint(5, 10)
        items = self._pick_items(num_items)
        tax_percent = self.rng.choice(NORMAL_TAX_RATES)

        anomaly_pool = [
            "price_anomaly", "duplicate_items",
            "abnormal_tax", "round_number_fraud",
        ]
        num_anomalies = self.rng.randint(1, min(3, len(anomaly_pool)))
        selected_anomalies = self.rng.sample(anomaly_pool, num_anomalies)

        anomaly_details = {}

        for anomaly in selected_anomalies:
            if anomaly == "price_anomaly":
                # One item priced absurdly high (10-50x normal)
                idx = self.rng.randint(0, len(items) - 1)
                original_price = items[idx]["unit_price"]
                inflated_price = round(original_price * self.rng.uniform(10, 50), 2)
                items[idx]["unit_price"] = inflated_price
                anomaly_details["price_anomaly"] = {
                    "item_index": idx,
                    "item_name": items[idx]["name"],
                    "normal_price": original_price,
                    "inflated_price": inflated_price,
                }

            elif anomaly == "duplicate_items":
                # Duplicate an existing item exactly
                idx = self.rng.randint(0, len(items) - 1)
                duplicate = items[idx].copy()
                items.append(duplicate)
                anomaly_details["duplicate_items"] = {
                    "original_index": idx,
                    "duplicate_index": len(items) - 1,
                    "item_name": items[idx]["name"],
                }

            elif anomaly == "abnormal_tax":
                # Set tax rate to something absurd (35-75%)
                tax_percent = round(self.rng.uniform(35, 75), 1)
                anomaly_details["abnormal_tax"] = {
                    "tax_rate": tax_percent,
                    "normal_range": "5-10%",
                }

            elif anomaly == "round_number_fraud":
                # Force a suspiciously round total
                items_subtotal = sum(i["quantity"] * i["unit_price"] for i in items)
                target_total = round(items_subtotal / 1000) * 1000
                if target_total < 100:
                    target_total = 1000.0
                # Adjust the last item to hit the target
                items[-1]["unit_price"] = round(
                    (target_total / (1 + tax_percent / 100) - sum(
                        i["quantity"] * i["unit_price"] for i in items[:-1]
                    )) / items[-1]["quantity"],
                    2,
                )
                anomaly_details["round_number_fraud"] = {
                    "suspicious_total": target_total,
                }

        # Compute actual totals (after anomaly modifications)
        subtotal, tax, total = self._compute_correct_totals(items, tax_percent)

        return GeneratedInvoice(
            invoice_id=self._next_invoice_id(),
            vendor_name=self.rng.choice(VENDOR_NAMES),
            items=items,
            tax_percent=tax_percent,
            total_given=total,  # Mathematically correct but suspicious
            true_subtotal=subtotal,
            true_tax=tax,
            true_total=total,
            seeded_errors=[],
            seeded_anomalies=selected_anomalies,
            anomaly_details=anomaly_details,
        )

    # =========================================================================
    # Public API
    # =========================================================================

    def generate(self, task_name: str) -> GeneratedInvoice:
        """Generate an invoice appropriate for the given task."""
        generators = {
            "basic_validation": self.generate_basic,
            "error_detection": self.generate_with_errors,
            "anomaly_detection": self.generate_with_anomalies,
        }
        if task_name not in generators:
            raise ValueError(
                f"Unknown task: {task_name}. "
                f"Must be one of: {list(generators.keys())}"
            )
        return generators[task_name]()
