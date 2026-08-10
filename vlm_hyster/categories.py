"""The fixed label and prompt vocabulary used by the paper."""

CATEGORIES = (
    "contraceptive ring",
    "uterine horn",
    "senile atrophy",
    "endometrial polyps",
    "electrosurgical ring",
    "simple hyperplasia",
    "polypoid hyperplasia",
    "irregular proliferation",
    "proliferative endometrium",
    "uterine leiomyoma",
    "scissors",
    "intrauterine adhesions",
    "endometrial adenocarcinoma",
    "atypical hyperplasia",
    "secretory changes",
)

NUM_CLASSES = len(CATEGORIES) + 1
PROMPT_TEMPLATE = "the {category} in hysteroscopic image."

# This optional vocabulary is transcribed from the detailed-prompt ablation in the
# manuscript. The default experiment uses PROMPT_TEMPLATE, which performed best.
DETAILED_PROMPTS = {
    "contraceptive ring": "The contraceptive ring is observed as a smooth, pale circular loop with uniform thickness placed within the uterine cavity. A thin trailing filament may occasionally be visible under hysteroscopic view.",
    "uterine horn": "The uterine horn is identified as a small recess at the superolateral corner of the uterine cavity, characterized by the presence of the tubal ostium surrounded by pale mucosa with fine vascular patterns.",
    "senile atrophy": "Senile atrophy appears as a reduced uterine cavity with thin and pale endometrium. Vessels underneath endometrium may be clearly visible, and the surface typically appears smooth with minimal glandular folds.",
    "endometrial polyps": "Endometrial polyps appear as localized protruding lesions arising from the endometrium. They are usually smooth and well circumscribed, with either pedunculated or sessile morphology and visible feeding vessels.",
    "electrosurgical ring": "The electrosurgical ring appears as a metallic circular wire loop located at the distal end of the resectoscope. It is typically positioned adjacent to the target tissue during cutting or coagulation.",
    "simple hyperplasia": "Simple hyperplasia appears as diffusely thickened endometrium with an uneven or mildly polypoid surface. Dilated glandular openings and mild hyperemia may be observed.",
    "polypoid hyperplasia": "Polypoid hyperplasia appears as multiple broad-based polyp-like projections of thickened endometrium with an irregular, lobulated surface and prominent superficial vessels under hysteroscopic view.",
    "irregular proliferation": "Irregular proliferation appears as a patchy, unevenly thickened endometrium with variable glandular openings, a mildly shaggy surface, and focal areas of hyperemia under hysteroscopic view.",
    "proliferative endometrium": "The proliferative endometrium appears as a relatively smooth or mildly textured endometrial lining with regular glandular openings and evenly distributed fine vessels.",
    "uterine leiomyoma": "Uterine leiomyoma appears as a well-defined rounded mass protruding into the uterine cavity. The lesion has a smooth surface, pale or whitish coloration, and stretched overlying endometrium with sparse surface vessels.",
    "scissors": "Hysteroscopic scissors appear as slender metallic blades emerging from the instrument channel, with a straight or slightly curved tip used for controlled mechanical cutting.",
    "intrauterine adhesions": "Intrauterine adhesions present as fibrous bands or membranous sheets bridging opposing uterine walls. Dense adhesions may distort or partially obliterate the uterine cavity.",
    "endometrial adenocarcinoma": "Endometrial adenocarcinoma appears as an irregular mass or papillary lesion with heterogeneous surface architecture and abnormal tortuous vessels. Contact bleeding may be observed.",
    "atypical hyperplasia": "Atypical hyperplasia presents as focal or diffuse endometrial thickening with an irregular or coarse surface pattern and increased vascularity compared with benign hyperplasia.",
    "secretory changes": "Secretory changes appear as a thickened and edematous endometrium with a soft surface texture and scattered glandular openings. Small punctate hemorrhages may occasionally be present.",
}


def category_name(category_id: int) -> str:
    """Return a foreground class name for a label id (1..15)."""
    if not 1 <= category_id <= len(CATEGORIES):
        raise ValueError(f"category_id must be in [1, {len(CATEGORIES)}], got {category_id}")
    return CATEGORIES[category_id - 1]


def category_id(category: str) -> int:
    """Return the foreground label id for a category name."""
    try:
        return CATEGORIES.index(category.strip().lower()) + 1
    except ValueError as exc:
        raise ValueError(f"unknown hysteroscopic category: {category!r}") from exc


def build_prompts(categories=CATEGORIES, detailed: bool = False) -> list[str]:
    """Build the paper's default P2 prompts or its optional P3 prompts."""
    if detailed:
        return [DETAILED_PROMPTS[name] for name in categories]
    return [PROMPT_TEMPLATE.format(category=name) for name in categories]

