"""مولّد تلقائياً — مكتبة tabulargrpo لـ APL.

مكتبة tabulargrpo للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية tabulargrpo، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TABULARGRPO_FUNCS = {
    "تابولارجربو_تابولارجربو_كلاسيفير_تابولار_GRPO_كلاسيفير": "tabulargrpo.tabulargrpo_classifier.TabularGRPOClassifier",
    "تابولارجربو_تابولارجربو_كلاسيفير_تابولار_GRPO_كلاسيفير_بريديكت": "tabulargrpo.tabulargrpo_classifier.TabularGRPOClassifier.predict",
    "تابولارجربو_تابولارجربو_كلاسيفير_تابولار_GRPO_كلاسيفير_فيت": "tabulargrpo.tabulargrpo_classifier.TabularGRPOClassifier.fit",
    "تابولارجربو_تابولارجربو_كلاسيفير_تابولار_GRPO_كلاسيفير_يفالوات": "tabulargrpo.tabulargrpo_classifier.TabularGRPOClassifier.evaluate",
    "تابولارجربو_موديلس_ترانسفورمير_ترانسفورمير": "tabulargrpo.models.transformer.Transformer",
    "تابولارجربو_موديلس_ترانسفورمير_ترانسفورمير_فوروارد": "tabulargrpo.models.transformer.Transformer.forward",
    "تابولارجربو_موديلس_ترانسفورمير_لتا_لاتينت_ترانسفورمير": "tabulargrpo.models.transformer_lta.LatentTransformer",
    "تابولارجربو_موديلس_ترانسفورمير_لتا_لاتينت_ترانسفورمير_فوروارد": "tabulargrpo.models.transformer_lta.LatentTransformer.forward",
    "تابولارجربو_موديلس_ترانسفورمير_موي_مو_E_ترانسفورمير": "tabulargrpo.models.transformer_moe.MoETransformer",
    "تابولارجربو_موديلس_ترانسفورمير_موي_مو_E_ترانسفورمير_فوروارد": "tabulargrpo.models.transformer_moe.MoETransformer.forward",
    "تابولارجربو_ينفيرينك_بريديكت": "tabulargrpo.inference.predict",
}

TABULARGRPO_CONSTS = {
}

IMPORT_MODULES = ['tabulargrpo', 'tabulargrpo.inference', 'tabulargrpo.models.transformer', 'tabulargrpo.models.transformer_lta', 'tabulargrpo.models.transformer_moe', 'tabulargrpo.tabulargrpo_classifier']
IMPORT_CHECK = r"(?<![\w.])(?:tabulargrpo)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TABULARGRPO_HELP = [
    "# tabulargrpo - مكتبة tabulargrpo للغة APL",
]

_TABULARGRPO_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _tabulargrpo_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TABULARGRPO_CONSTS:
        return TABULARGRPO_CONSTS[word]
    if word in TABULARGRPO_FUNCS:
        return TABULARGRPO_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TABULARGRPO_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TABULARGRPO_TOKEN.sub(_tabulargrpo_replace, text)
