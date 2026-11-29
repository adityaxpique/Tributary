"""Read/write `model.yaml` and provide the `trib init` templates."""

from __future__ import annotations

from pathlib import Path

import yaml

from tributary.models import CanonicalModel

MODEL_TEMPLATE = """\
# Canonical model: the entities and fields every source is mapped onto.
# Field types: string, name, org_name, email, phone, address, postcode, date, datetime,
#              int, float, money, id, bool
source_priority: [finance, crm, erp]      # for the source_priority survivorship rule
entities:
  - name: customer
    description: A person or business that buys from us.
    key: customer_id                       # source-local key (use a+b for composite keys)
    timestamp_field: updated_at            # enables the most_recent survivorship rule
    match_fields: [full_name, company_name, email, phone, address_line1, postcode]
    fields:
      - {name: customer_id, type: id, required: true}
      - {name: full_name, type: name}
      - {name: company_name, type: org_name}
      - {name: email, type: email}
      - {name: phone, type: phone}
      - {name: address_line1, type: address}
      - {name: postcode, type: postcode}
      - {name: updated_at, type: datetime}
      # - {name: email, type: email, survivorship: most_recent}   # override the default rule
  - name: order
    key: order_id
    fields:
      - {name: order_id, type: id, required: true}
      - {name: customer_id, type: id}
      - {name: order_date, type: date}
relationships:
  - {from_field: order.customer_id, to_field: customer.customer_id}
"""

CONFIG_TEMPLATE = """\
# Tributary configuration
default_region: IE              # phone normalisation default
mapping:
  auto_approve_threshold: 0.9   # only used with --auto-approve
  ignore_below: 0.45
  weights: {name: 0.5, type: 0.3, overlap: 0.2, llm: 0.3}
resolve:
  method: fellegi_sunter        # or lr (needs >= 50 labels)
  upper: null                   # match threshold on posterior probability (null = auto)
  lower: null
  cohesion_threshold: 0.5       # split clusters whose weakest internal link is below this
  max_llm_calls: 200
llm:
  provider: fake                # fake | anthropic
  model: claude-sonnet-5-5
  adjudication_model: claude-haiku-5-5
"""


def load_model(path: Path | str) -> CanonicalModel:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return CanonicalModel.model_validate(data)


def save_model(model: CanonicalModel, path: Path | str, header: str = "") -> None:
    data = model.model_dump(exclude_defaults=True)
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(header + text, encoding="utf-8")
