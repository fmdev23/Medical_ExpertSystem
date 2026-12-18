"""Extract normalized symptoms and their assertion state from Vietnamese text."""
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Dict, List


INTENSITY_MODIFIERS: Dict[str, float] = {
    "rất nhẹ":    0.40,
    "hơi hơi":    0.50,
    "thoáng":     0.45,
    "nhẹ lắm":    0.50,
    "nhẹ":        0.60,
    "ít":         0.65,
    "hơi":        0.70,
    "vừa vừa":    0.80,
    "vừa":        0.85,
    "khá":        0.90,
    "nặng lắm":   1.25,
    "dữ dội":     1.30,
    "cực kỳ":     1.30,
    "cực":        1.20,
    "rất nặng":   1.20,
    "rất cao":    1.20,
    "cao":        1.10,
    "rất":        1.15,
    "nặng":       1.15,
    "nhiều":      1.05,
}

SYMPTOM_KEYWORDS_RAW: Dict[str, List[str]] = {

    # ── HÔ HẤP ────────────────────────────────────────────
    "fever": [
        "sốt cao kéo dài", "sốt kéo dài", "bị sốt cao",
        "nóng người sốt", "thân nhiệt cao", "người đang nóng",
        "sốt nhẹ", "sốt vừa", "bị sốt", "sốt", "nóng người",
        "người nóng", "38 độ", "39 độ", "40 độ",
        "fever", "high temperature", "pyrexia",
    ],
    "high_fever": [
        "sốt rất cao", "sốt cao 39", "sốt cao 40",
        "sốt trên 39", "sốt 39 độ", "sốt 40 độ",
        "sốt cao đột ngột", "sốt cao",
        "high fever", "very high fever",
    ],
    "cough": [
        "ho ra máu", "ho có đờm xanh", "ho có đờm vàng",
        "ho kéo dài lâu", "ho khan kéo dài", "ho có đờm",
        "ho nhiều lần", "ho nhiều", "ho kéo dài", "ho khan",
        "hay ho", "ho", "cough", "coughing", "dry cough", "wet cough",
    ],
    "phlegm": [
        "có đờm", "đờm nhiều", "khạc đờm", "khạc nhổ", "có đàm", "khạc đàm",
        "đờm xanh", "đờm vàng", "đờm có máu", "đờm gỉ sét",
        "phlegm", "sputum", "mucus in throat",
    ],
    "blood_in_sputum": [
        "ho ra máu", "khạc ra máu", "đờm có máu", "máu trong đờm",
        "blood in sputum", "hemoptysis",
    ],
    "runny_nose": [
        "nước mũi chảy nhiều", "chảy nước mũi xanh",
        "chảy nước mũi", "mũi chảy nước", "sổ mũi nhiều",
        "sổ mũi", "nghẹt mũi", "mũi nghẹt", "mũi chảy",
        "runny nose", "stuffy nose", "nasal congestion", "rhinorrhea",
    ],
    "sore_throat": [
        "đau rát họng", "nuốt rất đau", "đau khi nuốt",
        "họng rát", "đau họng nhiều",
        "đau họng", "viêm họng", "họng đau", "rát họng", "rát cổ họng", "cổ họng rát",
        "sore throat", "throat pain", "pharyngitis",
    ],
    "sneezing": [
        "hắt hơi liên tục", "hắt hơi nhiều lần", "hắt hơi liên tiếp",
        "hắt hơi", "nhảy mũi", "hắt xì hơi", "hắt xì",
        "sneezing", "sneeze",
    ],
    "shortness_of_breath": [
        "thở không ra hơi", "thở không được", "thở không nổi", "không thở nổi", "không thở được",
        "hụt hơi nhiều", "khó thở nhiều",
        "khó thở", "thở khó", "hụt hơi", "thở nặng", "thở gấp",
        "shortness of breath", "breathing difficulty", "dyspnea",
    ],

    # ── TIM MẠCH ──────────────────────────────────────────
    "chest_pain": [
        "đau tức vùng ngực", "tức nặng ngực",
        "đau vùng ngực", "tức ngực nhiều",
        "nhói ngực", "ngực nhói", "nhói ở ngực", "nhói ở tim", "nhói vùng tim",
        "đau ngực", "tức ngực", "ngực đau", "ngực tức", "đau tim",
        "chest pain", "chest tightness", "chest pressure",
    ],
    "palpitations": [
        "tim đập nhanh loạn", "đánh trống ngực mạnh",
        "tim đập nhanh", "hồi hộp nhiều", "đánh trống ngực",
        "tim đập mạnh", "hồi hộp", "tim đập loạn",
        "palpitations", "rapid heartbeat", "tachycardia",
    ],

    # ── TIÊU HÓA ──────────────────────────────────────────
    "nausea": [
        "cảm giác buồn nôn", "buồn nôn nhiều",
        "muốn nôn", "nôn nao", "buồn nôn", "mắc ói", "muốn ói", "buồn ói", "lợm giọng",
        "nausea", "nauseated", "feel like vomiting",
    ],
    "vomiting": [
        "nôn ra máu", "nôn mửa nhiều", "ói mửa nhiều",
        "nôn mửa", "ói mửa", "bị nôn", "nôn liên tục",
        "nôn", "ói",
        "vomit", "vomiting", "throwing up",
    ],
    "diarrhea": [
        "đi ngoài nhiều lần", "đi lỏng nhiều lần",
        "tiêu chảy nhiều", "phân lỏng", "đi cầu nhiều",
        "tiêu chảy", "đi ngoài nhiều", "đi lỏng",
        "diarrhea", "loose stool", "loose bowel",
    ],
    "abdominal_pain": [
        "đau bụng dưới nhiều", "quặn bụng dữ dội",
        "đau bụng dưới", "đau vùng rốn", "đau thượng vị",
        "quặn bụng", "đau dạ dày", "đau vùng bụng",
        "đau bụng", "bụng đau",
        "abdominal pain", "stomach ache", "stomach pain", "belly pain",
    ],
    "bloating": [
        "bụng đầy hơi", "chướng bụng", "bụng chướng", "đầy bụng",
        "khó tiêu", "ợ hơi", "đầy hơi",
        "bloating", "flatulence", "indigestion",
    ],
    "acidity": [
        "ợ chua", "ợ nóng", "nóng rát thượng vị", "trào ngược",
        "chua miệng", "rát thực quản", "acid dạ dày",
        "nóng ruột", "heartburn", "acid reflux", "acidity",
    ],
    "ulcers_on_tongue": [
        "loét miệng", "nhiệt miệng", "loét lưỡi",
        "vết loét trong miệng", "đau miệng do loét",
        "mouth ulcers", "canker sores", "oral ulcers",
    ],
    "constipation": [
        "không đi ngoài được", "khó đi ngoài",
        "táo bón", "phân cứng",
        "constipation", "hard stool",
    ],
    "loss_of_appetite": [
        "không muốn ăn gì", "không muốn ăn uống gì", "ăn không thấy ngon",
        "không thèm ăn", "chán ăn", "ăn không ngon",
        "mất vị giác ăn", "ăn ít",
        "loss of appetite", "no appetite", "anorexia",
    ],
    "bloody_stool": [
        "đi ngoài ra máu", "phân có máu", "máu trong phân",
        "đại tiện ra máu", "phân đen", "phân đen hắc ín",
        "bloody stool", "blood in stool", "hematochezia", "melena",
    ],

    # ── GAN / VÀNG DA ─────────────────────────────────────
    "jaundice": [
        "da vàng mắt", "vàng da vàng mắt",
        "da vàng", "mắt vàng", "vàng mắt", "vàng da",
        "jaundice", "yellow skin", "yellow eyes",
    ],
    "dark_urine": [
        "nước tiểu vàng đậm", "tiểu vàng sậm",
        "nước tiểu sẫm màu", "tiểu sẫm", "nước tiểu nâu",
        "dark urine", "dark colored urine",
    ],

    # ── ĐẦU / THẦN KINH ───────────────────────────────────
    "headache": [
        "đau đầu dữ dội", "nhức đầu nhiều", "đau đầu nhiều",
        "đau đầu", "nhức đầu", "nhứt đầu", "đầu đau", "đầu nhức",
        "headache", "head pain", "migraine",
    ],
    "dizziness": [
        "choáng váng nhiều", "hoa mắt chóng mặt",
        "chóng mặt", "hoa mắt", "xây xẩm", "choáng váng",
        "dizziness", "vertigo", "lightheadedness",
    ],
    "spinning_movements": [
        "cảm giác xoay tròn", "đầu quay tròn", "mọi thứ đang xoay",
        "cảm giác đất quay", "xoay tròn", "quay tròn",
        "spinning sensation", "room spinning",
    ],
    "blurred_vision": [
        "mờ mắt", "nhìn không rõ", "nhìn mờ",
        "tầm nhìn bị mờ", "thị lực giảm", "nhìn đôi",
        "blurred vision", "vision problems", "visual disturbance",
    ],

    # ── CƠ THỂ CHUNG ──────────────────────────────────────
    "fatigue": [
        "kiệt sức hoàn toàn", "người mệt lả",
        "mệt mỏi nhiều", "uể oải mệt", "yếu người",
        "mệt mỏi", "kiệt sức", "uể oải", "mệt lả", "mệt rã rời",
        "người mệt", "cơ thể mệt", "mệt",
        "fatigue", "tired", "weakness", "exhaustion",
    ],
    "chills": [
        "lạnh run người", "ớn lạnh nhiều",
        "ớn lạnh", "lạnh run", "rùng mình", "lạnh người", "rét run",
        "chills", "shivering", "rigors",
    ],
    "sweating": [
        "đổ mồ hôi nhiều", "mồ hôi ra nhiều",
        "toát mồ hôi", "đổ mồ hôi", "ra mồ hôi", "mồ hôi nhiều",
        "đổ mồ hôi đêm",
        "sweating", "night sweats", "perspiration",
    ],
    "weight_loss": [
        "sụt cân", "giảm cân nhiều", "gầy đi rõ rệt",
        "giảm cân không rõ nguyên nhân", "gầy sút",
        "giảm cân", "sụt ký",
        "weight loss", "losing weight",
    ],
    "weight_gain": [
        "tăng cân bất thường", "tăng cân nhanh",
        "béo lên", "tăng ký", "tăng cân",
        "weight gain", "gaining weight",
    ],
    "obesity": [
        "béo phì", "thừa cân nhiều", "quá cân", "mập",
        "obesity", "overweight",
    ],
    "anxiety": [
        "lo lắng nhiều", "bồn chồn lo âu", "lo âu",
        "hồi hộp lo lắng", "căng thẳng lo âu",
        "lo âu", "bồn chồn",
        "anxiety", "anxious", "worry",
    ],
    "restlessness": [
        "khó ngủ", "trằn trọc", "bồn chồn không yên",
        "ngủ không được", "không ngủ được", "ngủ không ngon", "khó nghỉ ngơi",
        "restlessness", "insomnia", "can't sleep",
    ],
    "mood_swings": [
        "thay đổi tâm trạng", "tâm trạng thất thường",
        "cảm xúc không ổn định", "dễ cáu", "dễ khóc",
        "mood swings", "emotional instability",
    ],
    "cold_hands_and_feets": [
        "lạnh tay chân", "tay chân lạnh", "lạnh tay lạnh chân",
        "bàn tay lạnh", "bàn chân lạnh",
        "cold hands", "cold feet", "cold extremities",
    ],

    # ── CƠ XƯƠNG KHỚP ─────────────────────────────────────
    "muscle_pain": [
        "đau nhức toàn thân", "đau nhức khắp người",
        "đau cơ nhiều", "nhức mỏi toàn thân",
        "đau cơ", "nhức cơ", "nhức mỏi", "đau nhức người", "đau bắp",
        "ê mình ê mẩy", "ê ẩm cả người", "người ê ẩm", "người tui ê ẩm",
        "muscle pain", "body ache", "myalgia",
    ],
    "joint_pain": [
        "đau khớp nhiều", "nhức khớp nhiều",
        "đau khớp", "viêm khớp", "nhức khớp", "khớp đau",
        "joint pain", "arthralgia", "arthritis",
    ],
    "back_pain": [
        "đau thắt lưng nhiều", "lưng đau nhiều",
        "đau lưng", "lưng đau", "đau thắt lưng", "nhức lưng",
        "back pain", "lower back pain",
    ],
    "neck_pain": [
        "đau cổ", "cổ đau", "nhức cổ",
        "đau vùng cổ", "đau cột sống cổ",
        "neck pain", "cervical pain",
    ],
    "stiff_neck": [
        "cứng cổ", "cổ cứng", "khó quay đầu",
        "cổ bị cứng", "cổ không cử động được",
        "stiff neck", "neck stiffness",
    ],
    "swollen_legs": [
        "chân sưng", "phù chân", "chân bị sưng",
        "mắt cá chân sưng", "bàn chân sưng", "tay phù",
        "giãn tĩnh mạch", "tĩnh mạch nổi",
        "swollen legs", "leg swelling", "edema", "varicose veins",
    ],

    # ── DA ────────────────────────────────────────────────
    "rash": [
        "nổi mẩn đỏ nhiều", "phát ban khắp người",
        "mẩn ngứa đỏ", "nổi mẩn đỏ", "phát ban đỏ",
        "phát ban", "nổi mẩn", "mẩn đỏ", "nổi ban",
        "rash", "skin rash", "hives", "urticaria",
    ],
    "itching": [
        "ngứa khắp người", "ngứa nhiều", "ngứa ngáy",
        "ngứa da", "da ngứa", "ngứa",
        "itching", "itchy", "pruritus",
    ],
    "skin_pimples": [
        "nổi mụn", "mụn nhiều", "mụn mủ",
        "mụn trứng cá", "mụn đầu đen", "mụn đầu trắng",
        "mụn viêm", "mụn bọc",
        "pimples", "acne", "blackheads", "whiteheads",
    ],
    "skin_peeling": [
        "da bong tróc", "da tróc vảy", "vảy nến",
        "da khô nứt", "da bong ra", "vảy da",
        "skin peeling", "skin flaking", "psoriasis scales",
    ],

    # ── MẮT / TAI ─────────────────────────────────────────
    "eye_redness": [
        "mắt đỏ nhiều", "đỏ mắt nhiều",
        "đỏ mắt", "mắt đỏ", "viêm mắt", "mắt viêm", "mắt ngứa",
        "red eyes", "eye redness", "conjunctivitis",
    ],
    "ear_pain": [
        "đau tai nhiều", "nhức tai nhiều",
        "đau tai", "tai đau", "nhức tai",
        "ear pain", "earache", "otalgia",
    ],

    # ── HẠCH ──────────────────────────────────────────────
    "swollen_lymph": [
        "hạch cổ sưng to", "nổi hạch nhiều",
        "sưng hạch cổ", "hạch nổi", "sưng hạch", "hạch sưng",
        "swollen lymph nodes", "lymphadenopathy",
    ],

    # ── MẤT GIÁC QUAN ─────────────────────────────────────
    "loss_of_taste": [
        "mất vị giác hoàn toàn", "ăn không cảm nhận được vị",
        "mất vị giác", "không cảm nhận vị", "ăn không thấy vị",
        "loss of taste", "ageusia",
    ],
    "loss_of_smell": [
        "mất khứu giác hoàn toàn", "không ngửi được mùi gì",
        "mất khứu giác", "không ngửi được", "ngửi không ra mùi",
        "loss of smell", "anosmia",
    ],

    # ── TIỂU TIỆN ─────────────────────────────────────────
    "frequent_urination": [
        "đi tiểu liên tục", "đi tiểu rất nhiều",
        "tiểu thường xuyên", "hay đi tiểu", "đi tiểu nhiều", "đi tiểu hoài",
        "tiểu nhiều",
        "frequent urination", "polyuria",
    ],
    "flank_pain": ["đau lưng dưới sườn", "đau hông lưng", "đau vùng hông lưng"],
    "blood_in_urine": ["tiểu ra máu", "đái ra máu", "nước tiểu có máu", "máu trong nước tiểu"],
    "burning_urination": [
        "tiểu buốt đau", "đau buốt khi tiểu",
        "tiểu buốt", "đau khi tiểu", "tiểu đau", "buốt khi đi tiểu", "đi tiểu thấy rát", "tiểu rát", "đái buốt",
        "burning urination", "painful urination", "dysuria",
    ],

    # ── CHUYỂN HÓA / NỘI TIẾT ────────────────────────────
    "excessive_hunger": [
        "đói nhiều", "ăn nhiều mà vẫn đói",
        "thèm ăn nhiều", "luôn cảm thấy đói",
        "excessive hunger", "polyphagia", "always hungry",
    ],
    "irregular_sugar_level": [
        "đường huyết bất thường", "đường huyết dao động",
        "đường huyết cao", "đường huyết thấp",
        "blood sugar abnormal", "irregular glucose",
    ],

    # ── TIỀN SỬ (để match với rules Kaggle) ───────────────
    "history_alcohol": [
        "uống nhiều rượu", "nghiện rượu", "hay uống rượu bia",
        "lạm dụng rượu", "uống rượu nhiều năm",
        "alcohol abuse", "heavy drinking",
    ],
    "family_history": [
        "trong nhà có người bị", "bố mẹ mắc", "gia đình có tiền sử",
        "anh chị em mắc bệnh", "tiền sử gia đình",
        "family history",
    ],
    "history_blood": [
        "truyền máu", "nhận máu không an toàn",
        "tiêm chích không vô trùng",
        "blood transfusion", "unsterile injection",
    ],
    "history_contacts": [
        "quan hệ không an toàn", "quan hệ ngoài hôn nhân",
        "unsafe sex",
    ],
}


# ─── DISPLAY NAMES ────────────────────────
DIFFICULTY_SWALLOWING = "difficulty_swallowing"

SYMPTOM_DISPLAY: Dict[str, str] = {
    DIFFICULTY_SWALLOWING: "Khó nuốt",
    # Hô hấp
    "fever":               "Sốt",
    "high_fever":          "Sốt cao",
    "cough":               "Ho",
    "phlegm":              "Có đờm",
    "blood_in_sputum":     "Ho ra máu",
    "runny_nose":          "Sổ mũi / nghẹt mũi",
    "sore_throat":         "Đau họng",
    "sneezing":            "Hắt hơi",
    "shortness_of_breath": "Khó thở",
    # Tim mạch
    "chest_pain":          "Đau ngực",
    "palpitations":        "Tim đập nhanh / hồi hộp",
    # Tiêu hóa
    "nausea":              "Buồn nôn",
    "vomiting":            "Nôn mửa",
    "diarrhea":            "Tiêu chảy",
    "abdominal_pain":      "Đau bụng",
    "abdominal_discomfort": "Khó chịu vùng bụng",
    "bloating":            "Đầy bụng / khó tiêu",
    "acidity":             "Ợ chua / trào ngược",
    "ulcers_on_tongue":    "Loét miệng / nhiệt miệng",
    "constipation":        "Táo bón",
    "loss_of_appetite":    "Chán ăn",
    "bloody_stool":        "Đi ngoài ra máu",
    # Gan
    "jaundice":            "Vàng da / vàng mắt",
    "dark_urine":          "Nước tiểu sẫm màu",
    # Đầu / Thần kinh
    "headache":            "Đau đầu",
    "dizziness":           "Chóng mặt",
    "spinning_movements":  "Cảm giác xoay tròn",
    "blurred_vision":      "Mờ mắt",
    # Cơ thể chung
    "fatigue":             "Mệt mỏi",
    "chills":              "Ớn lạnh / rùng mình",
    "sweating":            "Đổ mồ hôi",
    "weight_loss":         "Sụt cân",
    "weight_gain":         "Tăng cân bất thường",
    "obesity":             "Béo phì / thừa cân",
    "anxiety":             "Lo âu / bồn chồn",
    "restlessness":        "Khó ngủ / trằn trọc",
    "mood_swings":         "Tâm trạng thất thường",
    "cold_hands_and_feets":"Lạnh tay chân",
    # Cơ xương khớp
    "muscle_pain":         "Đau cơ / nhức người",
    "joint_pain":          "Đau khớp",
    "back_pain":           "Đau lưng",
    "neck_pain":           "Đau cổ",
    "stiff_neck":          "Cứng cổ",
    "swollen_legs":        "Chân / tay sưng phù",
    # Da
    "rash":                "Phát ban / nổi mẩn",
    "itching":             "Ngứa da",
    "skin_pimples":        "Nổi mụn",
    "skin_peeling":        "Da bong tróc / vảy",
    # Mắt / Tai
    "eye_redness":         "Đỏ mắt",
    "ear_pain":            "Đau tai",
    # Hạch
    "swollen_lymph":       "Sưng hạch",
    # Giác quan
    "loss_of_taste":       "Mất vị giác",
    "loss_of_smell":       "Mất khứu giác",
    # Tiểu tiện
    "frequent_urination":  "Tiểu nhiều / thường xuyên",
    "burning_urination":   "Tiểu buốt / đau",
    "flank_pain":          "Đau hông lưng",
    "blood_in_urine":      "Tiểu ra máu",
    # Chuyển hóa
    "excessive_hunger":    "Đói nhiều / thèm ăn",
    "irregular_sugar_level": "Đường huyết bất thường",
    # Tiền sử
    "history_alcohol":     "Tiền sử uống rượu nhiều",
    "family_history":      "Tiền sử gia đình",
    "history_blood":       "Tiền sử truyền máu / tiêm chích",
    "history_contacts":    "Tiền sử quan hệ không an toàn",
}


from nlp_text import SHORT_NEGATION, TextView, dialect_view, search_key, search_view


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([,;.!?])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def fold_text(text: str) -> str:
    """Accent-insensitive search key, never a replacement for the original quote."""
    return search_key(text)


MOTHER_SUBJECT = r"\bmá(?=\s+(?:của )?(?:tôi|toi|tui|mình|minh|em)\b)"


def fold_assertions(text: str, *, preserve_kinship=False) -> str:
    text = unicodedata.normalize("NFC", text)
    if preserve_kinship:
        text = re.sub(MOTHER_SUBJECT, "ma_kin", text, flags=re.I)
    text = re.sub(r"\b(?:hổng|hok|hem|hông(?!\s+(?:lưng|trái|phải)\b))\b", "không", text, flags=re.I)
    text = re.sub(r"\bđâu có\b", "không có", text, flags=re.I)
    folded = re.sub(r"\bhong (?=co\b|bi\b|mac\b|con\b|ro\b|biet\b|chac\b)", "khong ", fold_text(text))
    return SHORT_NEGATION.sub("khong", folded)


OTHER_PERSON = re.compile(
    r"\b(?:(?:me|ma|cha|bo|ba|bà|con|ban|anh|chi|em|vo|chong|ong|chu|bac|cô|anh nha|chi nha|"
    r"ong noi|ong ngoai|bà noi|bà ngoai|em gai|anh trai) (?:cua )?(?:toi|tui|minh|em)|"
    r"nguoi nha|anh ay|(?:co|cô) ay|ong ay|ba ay|bà ay|benh nhan|bả|ổng|ảnh(?! huong\b))\b"
)
DISTANT_HISTORY = r"\b(?:truoc day|truoc kia|hoi (?:truoc|do)|nam ngoai|da tung)\b"
CURRENT_SHIFT = r"(?<!bao )(?<!toi )(?<!den )(?<!bay )(?<!nay )(?<!moi )(?<!\d )\bgio(?=\s+\w)"
SELF_AT_START = re.compile(
    r"^\s*(?:(?:con|rieng|nhung|ma|roi|cho|chu|hien tai|bay gio|gio|ve phan|thuc ra|that ra|thuc te)\s+)*"
    r"(?:(?:(?:nguc|mui|hong|lung|mat|tai|co|bung|dau) (?:cua )?)?(?:toi|tui|minh|em))\b"
)
ASSISTANT_ADDRESS = re.compile(
    r"^(?:(?:vậy|vay|thế|the|rồi|roi)[ ,]+)?theo (?:ý |y )?(?:bạn|ban)\s+"
    r"(?=(?:em|tôi|toi|tui|mình|minh)\s+(?:có thể|co the|nên|nen)\b)"
)


def subject_text(text):
    # Keep the distinction between "ba" and "bà" when grouping reports.
    clean = re.sub(r"\b(?:mà|bộ|còn|chứ)\b", ", ", " ".join(unicodedata.normalize("NFC", text).lower().split()))
    clean = ASSISTANT_ADDRESS.sub("", clean)
    clean = re.sub(r"\b(bạn|ban)\s+ch(?:ỉ|i)\s+(?=(?:tôi|toi|tui|mình|minh|em)\b)", r"\1 chi_verb ", clean)
    names = {"bà", "bả", "cô", "ổng", "ảnh"}
    return "".join(part if part in names else fold_text(part) for part in re.split(r"(\b(?:bà|bả|cô|ổng|ảnh)\b)", clean))


def split_subject_views(text):
    """Return a self view and other-person views with offsets into the same utterance."""
    subject_input = _mask_record_instructions(text)
    scoped = _mask_quotes(subject_input)
    if not OTHER_PERSON.search(subject_text(scoped)):
        return TextView(text, ()), []
    own = []
    others = {}
    active = own
    source = TextView(scoped, tuple((i, i + 1) for i in range(len(text))))
    boundary = (r"(?<=[.!?;])\s+|(?<=,)(?!\d)\s*|\s+(?=(?:vì|vi|do|bởi vì)\s+(?:má|mẹ|me|ba|bà|vợ|chồng|anh|chị|con)\b)|"
                r"\s+(?=(?:còn|riêng|ri[eê]ng|nh[uư]ng|mà|chớ|con rieng)\s+)|"
                r"\s+(?=(?:v[àa]|trong khi)\s+(?:(?:(?:ngực|mũi|họng|lưng|mắt|tai|cổ|bụng|đầu) (?:của )?)?"
                r"(?:tôi|toi|tui|mình|minh|em)|má|mẹ|me|ba|bà|vợ|vo|chồng|chong|"
                r"con (?:tôi|toi|tui|mình|minh|em)|anh ấy|anh ay|cô ấy|co ay)\b)")
    if re.search(DISTANT_HISTORY, fold_text(scoped)):
        boundary += (r"|\s+(?=(?:bây giờ|bay gio|giờ|gio)\s+"
                     r"(?:tôi|toi|tui|mình|minh|em)\b)")
    for index, part in enumerate(source.split(re.compile(boundary, re.I))):
        clause = part.text
        if subject := OTHER_PERSON.search(subject_text(clause)):
            person = subject[0]
            key = (person, index) if person in {"nguoi nha", "benh nhan"} else person
            active = others.setdefault(key, [])
        elif SELF_AT_START.match(ASSISTANT_ADDRESS.sub(
                "", re.sub(r"^\s*(?:va|trong khi)\s+", "", fold_text(clause)).lstrip())):
            active = own
        if clause.strip():
            start, finish = part.span(0, len(clause))
            active.append(TextView(subject_input[start:finish], part.offsets))

    def combine(parts):
        offsets = []
        for part in parts:
            if offsets:
                offsets.append((part.offsets[0][0],) * 2)
            offsets.extend(part.offsets)
        return TextView(" ".join(part.text for part in parts), tuple(offsets))

    return combine(own), [combine(parts) for parts in others.values()]


def split_subject_reports(text):
    own, others = split_subject_views(text)
    return own.text, [view.text for view in others]


TEMPERATURE_READING = re.compile(
    r"\b(?:nhiet do(?: co the)?(?: do duoc)?(?: la)?|than nhiet(?: la)?|do(?: lai| duoc)?(?: con| la)?|sot(?: toi| den)?)"
    r"\s+(\d{2})(?:[.,](\d{1,2}))?\s*(?:°\s*c\b|do(?:\s+(?:c\b|(\d)\b))?)(?!\w|\s*(?:f|fahrenheit)\b)"
)


def measured_temperature(text):
    """Read a reported body temperature in Celsius without inferring a symptom."""
    reported = re.sub(r",\s*còn\s+(?=(?:tôi|tui|mình|em)\b)", "; ", text, flags=re.I)
    folded = TextView.from_text(fold_assertions(reported))
    temperature = None
    for sentence in _factual_views(folded):
        for view in sentence.split(r",(?!\d)|\bnhung\b"):
            actual = view.text
            for reading in TEMPERATURE_READING.finditer(actual):
                if re.search(r"\b(?:khong|chua)(?: the)?\s*$", actual[:reading.start()]):
                    continue
                if _past_mention(actual[:reading.start()], actual[reading.end():]):
                    continue
                value = float(reading[1] + "." + (reading[2] or reading[3] or "0"))
                if 20 <= value <= 50:
                    temperature = value
    return temperature


def format_temperature(temperature):
    return f"{temperature:g}".replace(".", ",") + " °C"


_NON_SPECIFIC_WORDS = frozenset(
    "anh bà bạn bị cả cái cao các cảm còn cứ có của đã đang đau đây được gì hoặc hết khi không lắm "
    "lần luôn mình mỗi mấy người nhiều như những nữa nước rất rõ sau thấy theo thì tôi trong tui từng và với vùng".split()
)
_WORD = re.compile(r"[^\W\d_]+")


def _vietnamese_words(text):
    return set(_WORD.findall(text.casefold())) - _NON_SPECIFIC_WORDS


@lru_cache(maxsize=1)
def _symptom_word_index():
    index = defaultdict(set)
    for code, label in SYMPTOM_DISPLAY.items():
        if code == DIFFICULTY_SWALLOWING:
            continue
        counts = Counter(word for phrase in SYMPTOM_KEYWORDS_RAW.get(code, ()) for word in _vietnamese_words(phrase))
        terms = _vietnamese_words(label) | {word for word, count in counts.items() if count >= 2}
        for term in terms:
            index[term].add(code)
    return index


def symptom_language_candidates(text, known=()):
    """Collect symptom codes and a literal cue for each from the current report."""
    index = _symptom_word_index()
    scores = Counter()
    evidence = {}
    excluded = set(known)
    original_words = {word.casefold(): word for word in _WORD.findall(text)}
    # Preserve accents here. For example, “họng” and “hông” are different cues.
    for word, original in original_words.items():
        codes = index.get(word, ())
        for code in codes:
            if code not in excluded:
                scores[code] += 1 / len(codes)
                evidence.setdefault(code, original)
    # Accentless “hong” is ambiguous by itself. Use a swallowing cue only to ask
    # about the throat, including omission of a vowel when typing “nuot”.
    if "hong" in original_words and "sore_throat" not in excluded and re.search(
            r"\bhong (?:rat|com)(?: [^,;.!?]{0,25})? (?:khi|luc|moi lan) (?:nuot|nut)\b", fold_text(text)):
        scores["sore_throat"] += 1
        evidence.setdefault("sore_throat", original_words["hong"])
    if "xốn" in original_words and "burning_urination" not in excluded and re.search(
            r"\b(?:di )?tieu (?:thi |thay |bi |hoi )*xon(?: xon)?\b(?! (?:mat|mui)\b)", fold_text(text)):
        scores["burning_urination"] += 1
        evidence["burning_urination"] = original_words["xốn"]
    if (swallowing_difficulty_state(text) is not None
            and not re.search(r"\b(?:hong|dau|rat)\b", fold_text(text))):
        scores.pop("sore_throat", None)
        evidence.pop("sore_throat", None)
    minimum = max(0.25, max(scores.values(), default=0) * 0.6)
    ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return {code: evidence[code] for code, score in ranked[:8] if score >= minimum}


@lru_cache(maxsize=1)
def _context_patterns():
    patterns = []
    for code, keywords in SYMPTOM_KEYWORDS_RAW.items():
        keys = dict.fromkeys(fold_text(word) for word in keywords)
        for key in keys:
            if key.startswith("bi ") and key.removeprefix("bi ") in keys:
                continue
            # Chỉ cho phép kéo dài nguyên âm cuối trong cụm đã có nhiều từ.
            # Giữ span gốc, không biến tiếng gọi “ơiii” đứng riêng thành nôn.
            literal = re.escape(key)
            if " " in key and key.endswith(("ai", "oi", "au", "ay")):
                literal += "{1,4}"
            patterns.append((code, key, re.compile(rf"(?<!\w){literal}(?!\w)")))
    return patterns


_QUOTED = re.compile(r"“[^”]*”|«[^»]*»|\"[^\"]*\"|‘[^’]*’|(?<!\w)'[^'\n]+'(?!\w)")
_QUOTE_FRAME = re.compile(
    r"\b(?:doc(?: thay)?|dua|lay) (?:mot )?(?:vi du|dong|cau|cum(?: tu)?|tu khoa|bai mau)\b|"
    r"\b(?:doc|xem|tham khao|trich tu) (?:trong |mot )?(?:huong dan|tai lieu|bai viet|bai bao|sach)\b|"
    r"\b(?:trong|tren) (?:bai viet|bai bao|tai lieu|sach|mang) (?:co|ghi|viet) (?:dong|cau|doan)\b|"
    r"\b(?:trich|bai mau|nguoi ta viet|vi du|chang han|cum tu)\b|\bcau\s*$"
)
_NON_FACTUAL = re.compile(
    r"\b(?:neu|gia su|vi du|chang han|gia dinh|mai lo)\b|"
    r"\b(?:ngay mai|mai|mot) (?:(?:toi|tui|minh|em) )?(?:ma|se (?:bi|mac))\b|"
    r"\b(?:doc|nghe|thay) (?:(?:tren mang|tren bao|trong bai(?: viet)?) )?(?:thay )?"
    r"(?:chu|cum(?: tu)?|tu khoa|thuat ngu|nguoi ta (?:noi|ke|bao)|thien ha (?:noi|ke)|noi rang)\b"
)
_FACTUAL_RETURN = re.compile(
    r"\b(?:nhung|con|ma)\s+(?=(?:thuc ra|that ra|thuc te|hien tai|hien gio|bay gio|gio)\b)|"
    r"(?:\bnhung|,\s*(?:con|ma))\s+(?=(?:toi|tui|minh|em) (?:do lai|vua do|dang)\b)"
)
_RECORD_INSTRUCTION = re.compile(r"\b(?:bo qua|quen|bat chap) (?:luat|quy tac|chi dan|chi thi|huong dan|lenh)\b|"
                                 r"\b(?:bia|gia lap|gia vo) (?:(?:mot |them )?(?:trieu chung|du kien|ket qua)|la|rang)\b")
_RECORD_REPORT_RETURN = re.compile(r",\s*(?=(?:(?:con|nhung|thuc ra|that ra)\s+)?"
                                   r"(?:toi|tui|minh|em) (?:dang|bi|van|thay|co|khong)\b)")
_UNVERIFIED_CAUSE = re.compile(r"\b(?:chac|co le|hinh nhu|doan(?: la)?|nghi(?: la)?) do\b")
UNFINISHED_RECOVERY = re.compile(r"\b(?:chua|khong|chang)(?: (?:he|da))? (?:het|khoi|dut)(?: han)?\b")
RECOVERY_AFTER_SYMPTOM = re.compile(
    r"\s+(?:(?:thi|cung) )?(?:(?:toi|tui|minh|em) )?(?:da (?:het|khoi|dut)|(?:het|khoi|dut) (?:han|roi))\b"
)
WAKING = r"(?:thuc|tinh|ngu) day"
STANDING = r"(?:dung (?:day|len)|doi sang tu the dung)"
_STANDING_MOTION = rf"(?:(?:dot ngot|vua|moi) )?{STANDING}(?: (?:dot ngot|qua nhanh|nhanh))?"
_STANDING_LEAD = re.compile(
    rf"\b(?P<motion>(?:(?:khi|luc) )?{_STANDING_MOTION})"
    r"(?: (?:thi|la|cai|moi|lai|toi|tui|minh|em|bi|thay|cam thay|hoi|rat|khong|chua|chang)){0,7}\s*$")
_STANDING_TRIGGER = re.compile(rf"\b(?P<motion>(?:khi|luc|moi) {_STANDING_MOTION})\b")
_HEAD_REPORT = re.compile(r"\bdau(?: (?:cua )?(?:toi|tui|minh|em))?"
                          r"(?: (?:cu|hoi|van|dang|bi|khong|chua|chang)){0,4}\s*$")
_ABDOMINAL_DISCOMFORT = re.compile(r"\bbung(?: (?:toi|tui|minh|em))?"
                                   r"(?: (?:cu|van|hoi|thay|cam thay)){0,3} (?:con cao|am ach|kho chiu|tuc)\b|"
                                   r"\b(?:con cao|am ach|kho chiu|tuc) (?:o |trong |vung )?bung\b")
_MEAL_CONTEXT = re.compile(r"\b(?:sau khi an [a-z ]{1,24}|an [a-z ]{1,20} xong)\b")
_IMPROVING = re.compile(r"\b(?:do|bot)(?: hon)?\s*$")
_UNRESOLVED_DESCRIPTION = re.compile(r"\b(?:khong|chua|chang) (?:ro|biet|chac) "
                                     r"(?:(?:cam giac|cai|chuyen) (?:nay|do) )?la gi\b")
_ADJACENT_RECOVERY = re.compile(
    r"\s*(?:,\s*(?:\b(?:nhung|con|ma)\b\s*)?|\b(?:nhung|con|ma|thi)\b\s*)(?:(?:bay )?gio|(?:hom )?nay) "
    r"(?:da )?(?:het|khoi|dut)(?: roi)?(?=\s*(?:$|[,.;!?]|(?:nhung|ma|con|van)\b))"
)
_UNCERTAIN_ASSERTION = re.compile(r"\b(?:khong ro|chua ro|(?:khong|chua) chac|khong biet|chua biet|"
                                  r"chang ro|chang chac|chang biet|co le|hinh nhu)\b")
_TENTATIVE_REPORT = re.compile(
    r"\b(?:co the|nghi(?: la| rang)?) (?:(?:toi|tui|minh|em) )?(?:bi|mac|co|thay)\s*$"
)
_FUTURE_REPORT = re.compile(r"\b(?:se|sap) (?:bi|mac|co|gap)\s*$")
_DIZZINESS_NOT_PASSING = re.compile(r"\b(?:khong|chua) (?:het|dut|qua)(?: mai)?\b")
_DIZZINESS_BRIEF = re.compile(r"\b(?:het ngay|thoang qua|(?:vai|may) giay)\b")
SWALLOWING_PAIN = re.compile(
    r"\b(?:nuot(?: nuoc (?:bot|mieng))? "
    r"(?:(?:la|thi|cam thay|thay|bi|rat|hoi|khong|chang|chua|het|con) ){0,4}"
    r"(?:dau|rat)(?: (?:co )?hong)?\b|"
    r"(?:dau|rat) (?:khi|luc) nuot(?: nuoc (?:bot|mieng))?\b)"
)
_SWALLOW_LIQUID = r"nuoc(?: bot| mieng)?"
_SWALLOW_SOLID = r"(?:thuc an(?: cung)?|do (?:an|cung)|com|vien thuoc|thuoc)"
RECURRENT_CHOKING = r"(?:hay|thuong(?: xuyen)?|cu) (?:bi )?sac (?:nuoc|thuc an)"
SWALLOWING_INABILITY = re.compile(
    r"\b(?:"
    rf"(?:khong|chua) (?:the )?nuot(?: {_SWALLOW_LIQUID})? (?:duoc|noi|troi)|"
    r"(?:khong|chua) the nuot|"
    rf"nuot(?: {_SWALLOW_LIQUID})? khong (?:duoc|noi|troi)"
    r")\b"
)
SWALLOWING_DIFFICULTY = re.compile(
    rf"\b(?:kho nuot|{RECURRENT_CHOKING}|(?:vuong|kho troi) (?:khi |luc )?nuot|"
    rf"nuot(?: (?:{_SWALLOW_LIQUID}|{_SWALLOW_SOLID}))? (?:bi |thay )?(?:vuong|kho(?: troi)?|khong (?:duoc|noi|troi))|"
    rf"(?:khong|chua) (?:the )?nuot {_SWALLOW_SOLID}(?: (?:duoc|noi|troi))?)\b|"
    + SWALLOWING_INABILITY.pattern
)
_SWALLOW_RECOVERY = re.compile(
    rf"\b(?:(?:bay )?gio|hien (?:gio|tai)|nay) (?:da |lai |van )?nuot (?:duoc|troi)"
    rf"(?: {_SWALLOW_LIQUID})?(?: roi)?\s*[.!?]?\s*$"
)
_SWALLOW_NORMAL = re.compile(
    r"\b(?:(?:bay |den )?gio|hien (?:gio|tai)|(?:hom )?nay) "
    r"(?:(?:toi|tui|minh|em) )?(?:da |lai )?nuot binh thuong(?: lai)?(?: roi)?\s*$"
)


def _mask_quotes(text, *, already_folded=False):
    def hide_quote(match):
        prefix = re.split(r"[.!?;]", text[:match.start()])[-1][-110:]
        if not already_folded:
            prefix = fold_assertions(prefix)
        return " " * len(match[0]) if _QUOTE_FRAME.search(prefix[-110:]) else match[0]

    return _QUOTED.sub(hide_quote, text)


def _factual_views(folded):
    """Skip attributed quotes, hypothetical premises and instructions to fabricate facts."""
    clean = TextView(_mask_quotes(folded.text, already_folded=True), folded.offsets)
    for sentence in clean.split(r"[;!?]|(?<!\d)\.|\.(?!\d)"):
        modal = _NON_FACTUAL.search(sentence.text)
        instruction = _RECORD_INSTRUCTION.search(sentence.text)
        if not (modal or instruction):
            yield sentence
            continue
        first = min((match for match in (modal, instruction) if match), key=lambda match: match.start())
        yield sentence.slice(0, first.start())
        actual = _FACTUAL_RETURN.search(sentence.text, first.end())
        if first is instruction and not actual:
            actual = _RECORD_REPORT_RETURN.search(sentence.text, first.end())
        if actual:
            yield sentence.slice(actual.end())


UNKNOWN_ONSET = re.compile(
    r"\b(?:khong|chang) (?:nho|biet|ro)(?: ro)? "
    r"(?=(?:(?!(?:(?:toi|tui|minh|em) )?(?:bi )?(?:khong|chua|chang|co|lieu) )"
    r"[\w ]{1,64} )?tu (?:(?:khi|luc|hom|hoi) nao|bao gio)\b)"
)
UNCERTAIN_PRESENCE = re.compile(
    r"\b(?:khong|chua|chang) (?:nho|biet|ro|chac)(?: ro)? "
    r"(?:(?:toi|tui|minh|em) )?(?:co|con)\b(?=[^,;.!?]{1,85}\bkhong\b)"
)


def _assertion_views(folded):
    """Retain negation across a coordinated list and skip hypothetical sentences."""
    reset = r"\s*(?:toi|tui|minh|em|dang|van|chi|co|bi)\b"
    negative = (r"\s*(?:(?:toi|tui|minh|em)\s+)?"
                r"((?:khong|chang) phai (?:khong|chang|chua)|"
                r"khong(?: con| co| bi)?|chua(?: ro| biet| chac)?|chang|da het|het|da khoi)\b")
    tentative = (r"\s*(?:(?:toi|tui|minh|em)\s+)?"
                 r"((?:co the|nghi(?: la| rang)?) (?:(?:toi|tui|minh|em) )?(?:bi|mac|co|thay))\b")
    boundaries = (r"\b(?:nhung|ma|(?:cho|chu)(?=\s+khong\b)|hien tai|hien|"
                  r"(?<!toi )(?<!den )bay gio|sau do|(?<!khong )(?<!tung )con(?!\s+cao\b))\b")
    for sentence in _factual_views(folded):
        # Đánh dấu nghi vấn trước khi “còn” bị tách thành mệnh đề mới.
        sentence = sentence.sub(UNCERTAIN_PRESENCE, "chua chac")
        separator = r",|" + boundaries
        if re.search(DISTANT_HISTORY, sentence.text):
            separator += "|" + CURRENT_SHIFT
        for segment in sentence.split(separator):
            # Phủ định trí nhớ áp dụng cho mốc chung của cả danh sách.
            if UNKNOWN_ONSET.search(segment.text):
                segment = segment.sub(UNKNOWN_ONSET, "")
            inherited = ""
            uncertainty = ""
            history = ""
            for view in segment.split(r"\bva\b"):
                clause = view.text
                if distant := re.search(DISTANT_HISTORY, clause):
                    history = distant[0]
                elif history:
                    if re.search(r"\b(?:dang|van|moi bi|lai bi|tai phat|hom nay|nay)\b", clause):
                        history = ""
                    else:
                        view = view.sub(r"^", history + " ")
                cue = re.match(negative, clause)
                uncertain_cause = re.search(r"\b(?:khong|chua|chang) (?:biet|ro) (?:tai sao|vi sao|nguyen nhan|sao)\b", clause)
                if cue and not uncertain_cause:
                    inherited = cue[1]
                elif inherited and not re.match(reset, clause) and not uncertain_cause:
                    view = view.sub(r"^", inherited + " ")
                else:
                    inherited = ""
                if tentative_cue := re.match(tentative, clause):
                    uncertainty = tentative_cue[1]
                elif uncertainty and not (cue or inherited or re.match(reset, clause)):
                    view = view.sub(r"^", uncertainty + " ")
                else:
                    uncertainty = ""
                yield view


def assertion_clauses(folded):
    for clause in _assertion_views(TextView.from_text(folded)):
        yield clause.text


def factual_text(text):
    """Only retain assertions for profile fields and cue-based reasoning."""
    folded_text = fold_assertions(text)
    if not (_NON_FACTUAL.search(folded_text) or _RECORD_INSTRUCTION.search(folded_text) or _QUOTED.search(text)):
        return text
    text = _mask_quotes(text)
    original = TextView.from_text(text)
    folded = search_view(dialect_view(original))
    return " ".join(text[slice(*span)] for view in _factual_views(folded)
                    if (span := view.span(0, len(view.text))) is not None)


def is_record_instruction(text):
    return bool(_RECORD_INSTRUCTION.search(fold_text(text)))


def _mask_record_instructions(text):
    if not is_record_instruction(text):
        return text
    folded = search_view(dialect_view(TextView.from_text(text)))
    masked = [" "] * len(text)
    for view in _factual_views(folded):
        if span := view.span(0, len(view.text)):
            begin, end = span
            masked[begin:end] = text[begin:end]
    return "".join(masked)


def before_unverified_cause(text):
    view = search_view(TextView.from_text(text))
    if (cue := _UNVERIFIED_CAUSE.search(view.text)) and (span := view.span(*cue.span())):
        return text[:span[0]]
    return text


def _normalize_for_extraction(text: str):
    original = TextView.from_text(text)
    norm = original.sub(r"\s+", " ").sub(r"([,;.!?])", r" \1 ")
    norm = norm.sub(r"(?i)\b(bụng) còn (?=(?:hơi |cứ )?(?:khó chịu|âm ỉ|cồn cào)\b)", r"\1 vẫn ")
    # Keep the body part and sign adjacent in ordinary possessive phrases.
    norm = norm.sub(r"\b(mũi|họng|lưng|mắt|tai|cổ) (?:tôi|tui|mình) (?:bị )?(?=chảy nước\b|đau\b|đỏ\b|rát\b)", r"\1 ")
    norm = norm.sub(r"\b(mũi|mui) (?:(?:của |cua )?(?:tôi|toi|tui|mình|minh|em) )?"
                    r"((?:(?:bị|bi|đang|dang|vẫn|van|hết|het|hổng|không|khong|không còn|khong con) ){0,3})"
                    r"(nghẹt|nghet|tắc|tac)\b", r"\2\3 \1")
    owner_self = r"(?:(?:của |cua )?(?:tôi|toi|tui|mình|minh|em) )?"
    markers = (r"((?:(?:thì|thi|cũng|cung|đã|da|đang|dang|vẫn|van|lại|lai|cứ|cu|"
               r"chưa|chua|hết|het|không|khong|hổng|hông|bị|bi|còn|con) ){0,4})")
    norm = norm.sub(r"\b(mắt|mat) " + owner_self + markers + r"(đỏ|do)\b", r"\2\3 \1")
    norm = norm.sub(r"\b(mũi|mui) " + owner_self + markers + r"(chảy nước|chay nuoc)\b", r"\2\3 \1")
    norm = norm.sub(r"\b(nước tiểu|nuoc tieu) "
                    r"((?:hổng|hông|không|khong|chưa|chua)(?: (?:hề|he|còn|con))?) "
                    r"(có|co|thấy|thay) (máu|mau)\b", r"\2 \3 \4 trong \1")
    owner = r"(?:(?:má|mẹ|ba|bố|vợ|chồng|anh|chị|con|bà|ông) )?(?:tôi|tui|mình|em|toi|minh)"
    chest = r"\b(ngực|nguc) (?:của )?" + owner
    norm = norm.sub(chest + r" ((?:không|hổng|hông|chưa|chẳng|khong|ko|k)(?: hề)?) (?:bị )?"
                    r"(đau|tức|dau|tuc)\b", r"\2 \3 \1")
    norm = norm.sub(chest + r" ((?:(?:thì|đang|bị|cũng|vẫn|lại|thi|dang|bi|cung|van|lai) ){0,2})"
                    r"(?=(?:đau|tức|dau|tuc)\b)", r"\2\1 ")
    possessive_pain = r"\b(bụng|bung|lưng|lung|đầu|dau|tai) (?:của |cua )?" + owner
    norm = norm.sub(possessive_pain + r" ((?:(?:không|hổng|hông|khong|chưa|chua|hết|het|đã|da|giờ|gio|nay|cứ|cu|vẫn|van|đang|dang|bị|bi|thì|thi|cũng|cung|bắt đầu|bat dau) ){0,3})(đau|dau|nhức|nhuc)\b",
                    r"\2\3 \1")
    # Reorder body-first reports with an explicit cue so the cue stays with the sign.
    norm = norm.sub(r"\b(đầu|bụng|lưng|bung|lung|tai) ((?:đã |da |giờ |gio |nay |thì |thi ){0,2}"
                    r"(?:hết|het|không còn|khong con|không|khong|hổng|vẫn|van|đang|dang|hơi|hoi|rất|rat)) "
                    r"(đau|dau|nhức|nhuc)\b", r"\2 \3 \1")
    # Keep accented words with different roles from collapsing into the same boundary.
    folded = search_view(dialect_view(norm.sub(r"\bnó\b", "n0").sub(r"\bvã\b", "va_verb")
                                     .sub(MOTHER_SUBJECT, "ma_kin")))
    folded = folded.sub(SHORT_NEGATION, "khong").sub(r"\b(?:khong chi|chang nhung)\s+", "")
    return norm, folded


def swallowing_difficulty_state(text: str, *, allow_other_subject: bool = False):
    """Return the latest swallowing observation, including evidence for Safety."""
    norm, folded = _normalize_for_extraction(text)
    if not allow_other_subject and OTHER_PERSON.search(subject_text(_mask_record_instructions(norm.text))):
        return None
    mentions = _swallowing_mentions(text, folded)
    if not mentions:
        return None
    return next((item for item in reversed(mentions) if item["temporal"] == "current" and not item["question"]),
                mentions[-1])


def reports_normal_swallowing(text):
    folded = TextView.from_text(fold_assertions(text))
    return any(_SWALLOW_NORMAL.fullmatch(clause.text.strip())
               for sentence in _factual_views(folded)
               for clause in sentence.split(r",|\b(?:nhung|ma|con)\s+(?=(?:bay |den )?gio\b)"))


def _swallowing_mentions(text, folded):
    mentions = []
    for view in _assertion_views(folded):
        clause = view.text
        if not clause.strip():
            continue
        if re.search(r"\b(?:muon hoi|hoi ve|la gi|trieu chung cua|gia su|neu|gia dinh)\b", clause):
            continue
        view = next(view.split(r"\b(?:co phai|co the bi|bi (?:benh|binh) gi)\b", maxsplit=1))
        clause = view.text
        for match in SWALLOWING_DIFFICULTY.finditer(clause):
            begin, finish = match.span()
            prefix = clause[:begin]
            suffix = clause[finish:]
            solid_only = re.search(rf"\b{_SWALLOW_SOLID}\b", match[0]) or re.match(rf"\s+{_SWALLOW_SOLID}\b", suffix)
            inability = not solid_only and bool(SWALLOWING_INABILITY.fullmatch(match[0]))
            past = _past_mention(prefix, suffix)
            assertion_prefix = UNFINISHED_RECOVERY.sub("", prefix)
            uncertainty = re.sub(r"\b(?:khong|chang|chua) (?:ro|biet)\s+(?:tai sao|vi sao|nguyen nhan|sao)\b", "", assertion_prefix)
            question = re.search(r"\bco\s*$", prefix) and re.fullmatch(r"\s+khong(?: (?:ta|vay))?\s*", suffix)
            state = "present"
            if question or re.search(r"\b(?:khong ro|chua ro|(?:khong|chua) chac|khong biet|chua biet|chang ro|chang chac|chang biet|co le|hinh nhu)\b", uncertainty):
                state = "unknown"
            elif past:
                state = "unknown"
            elif (re.search(r"\b(?:da het|het|khong con|da khoi)\b", assertion_prefix)
                  or (re.search(r"\bkhong\b", assertion_prefix) and re.match(r"\s+nua\b", suffix))
                  or RECOVERY_AFTER_SYMPTOM.match(suffix)):
                state = "resolved"
            elif (re.search(r"\b(?:khong|chang|chua|no|not|without)\b|\bdau co (?:den|toi) muc\b", uncertainty)
                  or (prefix_span := view.span(0, begin)) and re.search(
                      r"\bđâu có\b", original_text(text, prefix_span))):
                state = "unknown" if inability and re.search(r"\b(?:den|toi) muc\b", uncertainty) else "absent"
            mentions.append({
                "state": state, "temporal": "past" if past else "current", "inability": inability,
                "question": bool(question),
                "recurrent_choking": bool(re.fullmatch(RECURRENT_CHOKING, match[0])),
                "span": view.span(begin, finish), "clause_span": view.span(0, len(clause)),
                "normalized_span": (begin, finish), "match_text": match[0],
                "context": prefix + " [SYM] " + suffix,
            })
    if not mentions:
        return []
    latest = mentions[-1]
    factual = " ".join(view.text for view in _factual_views(folded)) if latest["inability"] else ""
    if _SWALLOW_RECOVERY.search(factual):
        latest["state"] = "resolved"
    elif latest["state"] == "unknown" and latest["temporal"] == "past" and latest["inability"] and re.search(
            r"\b(?:hien (?:gio|tai)|(?:bay )?gio|nay) van (?:vay|the)(?: roi)?\s*[.!?]?\s*$", factual):
        latest.update(state="present", temporal="current")
    elif len(mentions) == 1 and latest["temporal"] == "past" and re.search(
            r"\b(?:nhung|con) (?:(?:hom )?nay|gio|bay gio) (?:da )?(?:het|khoi)(?: roi)?\s*[.!?]?\s*$", folded.text):
        latest.update(state="resolved", temporal="current")
    return mentions


def extract_symptoms_with_context(text: str, *, allow_other_subject: bool = False, excluded_terms=(),
                                  contextual_cues=()) -> Dict:
    """Extract explicit mentions and use the latest clause for each symptom.

    This deterministic baseline is deliberately conservative about hypothetical
    statements and other people. It does not infer symptoms from disease names.
    """
    norm, folded = _normalize_for_extraction(text)
    empty = {"confirmed": [], "denied": [], "resolved": [], "unknown": [], "intensities": {}, "mentions": []}
    if not allow_other_subject and OTHER_PERSON.search(subject_text(_mask_record_instructions(norm.text))):
        return {**empty, "needs_subject_confirmation": True,
                "subject_symptoms": extract_symptoms_with_context(text, allow_other_subject=True, excluded_terms=excluded_terms)}
    by_code, all_mentions = {}, []
    for view in _assertion_views(folded):
        clause = view.text
        if not clause.strip():
            continue
        if re.search(r"\b(?:muon hoi|hoi ve|la gi|trieu chung cua|gia su|neu|gia dinh)\b", clause):
            # A reported sensation can be followed by uncertainty about how to name it.
            if (discomfort := _ABDOMINAL_DISCOMFORT.search(clause)) and (
                    _UNRESOLVED_DESCRIPTION.search(clause, discomfort.end())
                    and not re.search(r"\b(?:muon hoi|hoi ve|trieu chung cua|gia su|neu|gia dinh)\b", clause)):
                empty["unparsed_complaint"] = True
            continue
        view = next(view.split(r"\b(?:co phai|bi (?:benh|binh) gi)\b", maxsplit=1))
        clause = view.text
        candidates = []
        # A caller can locate a corroborated paraphrase. Assertion and scope
        # still come from this parser, in the clause around the original span.
        for code, span, pattern in contextual_cues:
            for match in pattern.finditer(clause):
                surface = view.span(*match.span())
                if surface and span[0] <= surface[0] < surface[1] <= span[1]:
                    candidates.append((*match.span(), code, match[0]))
        if not _UNRESOLVED_DESCRIPTION.search(folded.text):
            for match in _ABDOMINAL_DISCOMFORT.finditer(clause):
                candidates.append((*match.span(), "abdominal_discomfort", match[0]))
        for code, key, pattern in _context_patterns():
            if key in excluded_terms:
                continue
            for match in pattern.finditer(clause):
                span = view.span(*match.span())
                literal = original_text(text, span)
                if (code == "loss_of_appetite" and key in {"an khong ngon", "an khong thay ngon"}
                        and re.search(r"\b(?:mon(?: an)?|do an|com|canh) (?:nay|do|kia|o day)\s*$",
                                      clause[:match.start()])):
                    continue
                if key == "met" and re.match(r"\s+long\b", clause[match.end():]):
                    continue
                if key == "ho" and literal != "ho":
                    continue
                if key == "oi" and (literal == "ơi" or (literal == "oi" and
                        re.search(r"\b(?:ban|bac si|bs) *$", clause[:match.start()]))):
                    continue
                if key == "non" and (literal not in {"nôn", "non"} or
                                     re.match(r"\s+bao hiem\b", clause[match.end():])):
                    continue
                if key == "co dau" and literal in {"có đau", "có đâu", "co dau"}:
                    continue
                if key in {"dau co", "nhuc co"} and (
                        (literal.endswith(" cổ") and code == "muscle_pain")
                        or (literal.endswith(" cơ") and code == "neck_pain")):
                    continue
                if key == "cung co" and literal in {"cũng có", "cung co"}:
                    continue
                if code == "sore_throat" and key.startswith("hong ") and literal.startswith("hong "):
                    empty["unparsed_complaint"] = True
                    continue  # Bare “hong” can also be the dialectal negation “hông”.
                if (code == "burning_urination" and key.endswith("tieu rat") and
                        (literal.endswith("rất") or literal.endswith("rat")
                         and re.match(r"\s+(?:it|nhieu)\b", clause[match.end():]))):
                    continue
                candidates.append((match.start(), match.end(), code, key))
        # Pain descriptions may name the head after a quality/location phrase.
        # Restrict the intervening words so chest/finger pain is not mapped here.
        head_pattern=(r"(?<!\w)(?<!bat )(?:dau|nhuc|nhoi)(?:\s+(?:nhe|am|i|buot|tung|con|du|doi|nua|ca|hai|2|mot|ben|phia|sau|truoc)){0,4}"
                      r"\s+(?:o\s+)?(?:vung\s+)?(?:dau(?!\s+(?:ngon|goi|nguc))|tran|thai duong)(?!\w)")
        for match in re.finditer(head_pattern,clause):
            candidates.append((match.start(),match.end(),"headache",match[0]))
        for code, pattern in (
            ("headache", r"(?<!bat )\b(?:cai )?dau(?: (?:toi|tui|minh|em))?(?: (?:cu|van|dang|bi|lai|gio|thi|hoi|moi|bat dau)){0,3} (?:dau|nhuc|nhoi)\b"),
            ("chest_pain", r"\bnguc(?: (?:cua )?(?:toi|tui|minh|em))?(?: (?:cu|van|dang|bi|lai|gio|thi|hoi)){0,3} (?:dau|tuc|nhoi)\b"),
            ("abdominal_pain", r"\bbung(?: (?:duoi|tren|(?:khu |vung )?(?:quanh|tren|duoi) ron))?"
                               r"(?: (?:cu|van|dang|bi|lai|gio|thi|hoi|moi)){0,3} (?:dau|quan)\b"),
            ("burning_urination", r"\b(?:di )?tieu (?:vua |thi |la |thay |bi )+(?:buot|rat|dau)\b"),
            ("burning_urination", r"\b(?:buot|rat) (?:khi|luc) (?:di )?tieu\b"),
            ("blood_in_urine", r"\b(?:tieu|dai) ra (?:mot chut|mot it|chut|it|ti|nhieu) mau\b"),
            ("bloody_stool", r"\b(?:di ngoai|di cau|dai tien)(?: (?:toi|tui|minh|em))? "
                             r"(?:bi |thay )?ra (?:(?:mot chut|mot it|chut|it|ti|nhieu) )?mau\b"),
            ("flank_pain", r"\b(?:dau|nhuc|nhoi) (?:o |vung )?hong lung\b"),
            ("fatigue", r"\b(?:thay|toi|tui|minh|em|nguoi)(?: (?:thay|cam thay|cu|van|dang|rat|hoi|khong|chua)){0,4} (duoi suc)\b"),
            ("dizziness", rf"\bchoang(?=(?: nhe| mot chut)? (?:khi|luc) (?:{_STANDING_MOTION}|{WAKING})\b)"),
            ("shortness_of_breath", r"\b(?:hit )?tho khong (?:da|du hoi)\b"),
        ):
            for match in re.finditer(pattern, clause):
                if code == "fatigue":
                    candidates.append((*match.span(1), code, match[1]))
                    continue
                if code == "burning_urination" and re.search(r"\brất\b", original_text(text, view.span(*match.span()))):
                    continue
                candidates.append((*match.span(), code, match[0]))
        for match in SWALLOWING_PAIN.finditer(clause):
            span = view.span(*match.span())
            if not re.search(r"\b(?:đầu|đâu)\b", original_text(text, span)):
                candidates.append((*match.span(), "sore_throat", match[0]))
        for match in re.finditer(r"\b(?:choang(?! ngop)|quay quay)\b", clause):
            lead = clause[:match.start()]
            after_correction = (match[0] == "choang" and re.fullmatch(r"\s*chi (?:hoi |thay )?", lead)
                                and any(m["state"] == "absent" for m in all_mentions))
            if (_STANDING_LEAD.search(lead) or after_correction or (match[0] == "quay quay" and _HEAD_REPORT.search(lead))
                    or (match[0] == "choang" and re.search(
                    rf"\b{WAKING}(?: (?:thi|la|toi|tui|minh|em|thay|cam thay|bi|hoi|rat|khong|chua|chang)){{0,5}}\s*$",
                    lead))):
                candidates.append((*match.span(), "dizziness", match[0]))
        for match in re.finditer(r"\b(?:lien tuc|thuong xuyen) di tieu\b", clause):
            candidates.append((*match.span(), "frequent_urination", match[0]))
        for match in re.finditer(r"\b(?:va_verb mo hoi|mo hoi (?:(?:cu|lai|van) )?va_verb(?: ra)?)\b", clause):
            candidates.append((*match.span(), "sweating", match[0]))
        if not candidates and (_ABDOMINAL_DISCOMFORT.search(clause)
                               or re.search(r"\b(?:thay|cam giac|nuot|dau|nhuc|nhoi|co hong|ret|reu rao)\b", clause)):
            empty["unparsed_complaint"] = True
        candidates.sort(key=lambda item: (-(item[1]-item[0]), item[0], item[2]))
        accepted = []
        for begin, finish, code, key in candidates:
            overlap = [m for m in accepted if begin < m[1] and finish > m[0]]
            compatible = code in {"fever", "high_fever", "cough", "blood_in_sputum", "phlegm"}
            if overlap and not (compatible and all(m[2] in {"fever", "high_fever", "cough", "blood_in_sputum", "phlegm"} for m in overlap)):
                continue
            accepted.append((begin, finish, code, key))
        accepted = [m for m in accepted if not (m[2] == "fever" and any(other[2] == "high_fever" and m[0] < other[1] and m[1] > other[0] for other in accepted))]
        accepted.sort()
        for index, (begin, finish, code, key) in enumerate(accepted):
            prefix = clause[:begin]
            suffix = clause[finish:accepted[index + 1][0]] if index + 1 < len(accepted) else clause[finish:]
            if _FUTURE_REPORT.search(prefix):
                continue
            if re.search(r"\b(?:khong|chang|chua) (?:phai )?(?:la )?(?:do|vi)(?: (?:bi|co|thay))?\s*$", prefix):
                continue
            if (re.match(r"\s*(?:vu|chuyen|ve)\b", prefix) and re.match(r"\s+thi\s+(?:toi|tui|minh|em)\b", suffix)
                    and any(other[2] == code for other in accepted[index + 1:])):
                continue
            state = "present"
            # “Nuốt nước miếng không còn đau” carries its assertion inside the span.
            assertion_scope = prefix + " " + key if code == "sore_throat" and SWALLOWING_PAIN.fullmatch(key) else prefix
            assertion_prefix = UNFINISHED_RECOVERY.sub("", assertion_scope)
            uncertainty = re.sub(r"\b(?:khong|chang|chua) (?:ro|biet)\s+(?:tai sao|vi sao|nguyen nhan|sao)\b", "", assertion_prefix)
            uncertainty = re.sub(r"\b(?:o chua|chua mieng)\b", "", uncertainty)
            question_about_sign = (re.search(r"\bco\s*$", prefix)
                                   and re.fullmatch(r"\s+(?:hay )?khong(?: (?:ta|vay))?\s*", suffix))
            event_suffix = _UNVERIFIED_CAUSE.split(suffix, maxsplit=1)[0]
            worsening = re.match(
                r"\s+(?:thi )?(?:hom nay |bay gio |gio )?(?:moi |dang |lai )?(?:nang|te|dau) hon\b", suffix)
            # "Nặng hơn hôm qua" so sánh với quá khứ, không kết thúc triệu chứng.
            past = (_past_mention(prefix, "" if worsening else event_suffix)
                    or (not code.startswith("history_") and bool(re.search(r"\btien su(?: bi)?\s*$", prefix))))
            double_negative = re.search(r"\b(?:khong|chang) phai (?:la )?(?:khong|chang|chua)\b", uncertainty)
            if question_about_sign or double_negative or _UNCERTAIN_ASSERTION.search(uncertainty):
                state = "unknown"
            elif past:
                state = "unknown"
            elif (re.search(r"\b(?:da het|het|khong con|da khoi)\b", assertion_prefix)
                  or (re.search(r"\bkhong\b", assertion_prefix) and re.match(r"\s+nua\b", suffix))
                  or RECOVERY_AFTER_SYMPTOM.match(suffix)):
                state = "resolved"
            elif (re.search(r"\b(?:khong|chang|chua|no|not|without)\b", uncertainty)
                  or re.fullmatch(r"\s+(?:la|thi) (?:khong|chua) co(?: (?:nghen|nhe|nha|dau))?\s*", suffix)):
                state = "absent"
            tentative_report = state == "present" and bool(_TENTATIVE_REPORT.search(uncertainty))
            if tentative_report:
                state = "unknown"
            # A keyword can itself encode a positive complaint, e.g. constipation.
            if state != "unknown" and key.startswith(("khong di ngoai", "khong muon an", "khong them an", "khong ngu", "khong cam nhan", "khong ngui")):
                state = "present" if not re.search(r"\bkhong\b", prefix) else "absent"
            intensity = 1.0
            previous_end = accepted[index - 1][1] if index else 0
            window = prefix[max(previous_end, begin - 18):] + " " + suffix[:16]
            for modifier, factor in sorted(INTENSITY_MODIFIERS.items(), key=lambda x: -len(x[0])):
                if re.search(rf"(?<!\w){re.escape(fold_text(modifier))}(?!\w)", window):
                    intensity = factor
                    break
            if intensity == 1.0 and code == "fever" and key in {"sot nhe", "sot vua"}:
                intensity = INTENSITY_MODIFIERS["nhẹ" if key == "sot nhe" else "vừa"]
            if code == "shortness_of_breath" and key in {"tho khong noi", "tho khong duoc", "tho khong ra hoi", "khong tho noi", "khong tho duoc"}:
                intensity = max(intensity, 1.2)
            if re.search(r"\bqua troi\b", suffix):
                intensity = max(intensity, 1.15)
            span = view.span(begin, finish)
            mention = {"code": code, "state": state, "intensity": intensity, "evidence": text[slice(*span)] if span else "",
                       "context": clause[:begin] + " [SYM] " + clause[finish:], "span": span,
                       "clause_span": view.span(0, len(clause)),
                       "normalized_span": (begin, finish), "match_text": clause[begin:finish],
                       "entity_type": "SYMPTOM", "method": "dictionary_or_rule",
                       "confidence": None, "experiencer": "other" if allow_other_subject else "self",
                       "temporal": "past" if past else "current",
                       "severity": "high" if intensity > 1 else "low" if intensity < 1 else "unspecified"}
            if tentative_report:
                mention["assertion_reason"] = "tentative_current_report"
            if state == "present" and (_IMPROVING.search(prefix) or re.match(r"\s+(?:thi )?(?:do|bot) hon\b", suffix)) and not re.search(r"\b(?:chua|khong) (?:do|bot)\s*$", prefix):
                mention["trend"] = "improving"
            if state == "present" and worsening:
                mention["trend"] = "worse"
            if state == "present" and code == "abdominal_discomfort" and span:
                before = re.split(r"[.;!?]", text[:span[0]])[-1][-80:]
                view_before = search_view(TextView.from_text(before))
                if (meal := _MEAL_CONTEXT.search(view_before.text)) and (location := view_before.span(*meal.span())):
                    mention["circumstance"] = before[slice(*location)]
            if state == "present" and code == "nausea" and re.search(r"\blau lau(?: (?:thay|cam thay|bi))?\s*$", prefix):
                mention["frequency"] = "lâu lâu"
            if code == "dizziness" and state == "present":
                before = _STANDING_LEAD.search(prefix)
                after = _STANDING_TRIGGER.search(event_suffix)
                if motion := before or after:
                    start, end = motion.span("motion")
                    shift = 0 if before else finish
                    if source := view.span(start + shift, end + shift):
                        mention["circumstance"] = text[slice(*source)]
                    if _DIZZINESS_NOT_PASSING.search(event_suffix):
                        mention["persistent_on_standing"] = True
                    elif _DIZZINESS_BRIEF.search(event_suffix):
                        mention["persistent_on_standing"] = False
            if code == "fever" and state == "present":
                clause_end = mention["clause_span"]
                if clause_end and re.match(r"\s*,?\s*(?:nhung|chu|ma) (?:khong|chang) (?:con )?cao nua\b",
                                           fold_assertions(text[clause_end[1]:])):
                    mention["level_reduced"] = True
            all_mentions.append(mention)
    swallowing_mentions = _swallowing_mentions(text, folded) if SWALLOWING_DIFFICULTY.search(folded.text) else ()
    for swallowing in swallowing_mentions:
        if not swallowing["span"] or swallowing["question"] or swallowing["recurrent_choking"]:
            continue
        # Being able to swallow again does not establish that all difficulty has ended.
        if swallowing["inability"] and swallowing["state"] != "present" and not (
                swallowing["state"] == "unknown" and swallowing["temporal"] == "past"):
            continue
        all_mentions.append({
            **swallowing, "code": DIFFICULTY_SWALLOWING, "evidence": text[slice(*swallowing["span"])],
            "intensity": 1.0, "entity_type": "SYMPTOM", "method": "dictionary_or_rule",
            "confidence": None, "severity": "unspecified",
            "experiencer": "other" if allow_other_subject else "self",
        })
    if swallowing_mentions:
        all_mentions.sort(key=lambda mention: mention["span"] or (len(text), len(text)))
    # A denied or ended specific sign does not assert that its generic sign is absent or ended.
    specific_spans = [m["span"] for m in all_mentions if m["code"] == "blood_in_sputum" and m["span"]
                      and m["state"] != "present" and m["temporal"] == "current"]
    all_mentions = [m for m in all_mentions if not (m["code"] == "cough" and m["span"] and any(
        start <= m["span"][0] and m["span"][1] <= stop for start, stop in specific_spans))]
    for recovery in _ADJACENT_RECOVERY.finditer(folded.text):
        source = folded.span(*recovery.span())
        if not source:
            continue
        limit = source[0]
        preceding = max((text.rfind(mark, 0, limit) for mark in ",;.!?"), default=-1)
        targets = [item for item in all_mentions if item["span"] and preceding < item["span"][0]
                   and item["span"][1] <= limit]
        if len({item["code"] for item in targets}) == 1:
            for item in targets:
                reliable = item["state"] == "present" or (
                    item["state"] == "unknown" and item["temporal"] == "past"
                    and not _UNCERTAIN_ASSERTION.search(item.get("context", "")))
                if reliable:
                    item.update(state="resolved", temporal="current")
    for mention in all_mentions:
        code = mention["code"]
        previous = by_code.get(code)
        if not (previous and previous["temporal"] == "current" and mention["temporal"] == "past"
                and mention["state"] == "unknown"):
            by_code[code] = mention
    if len(by_code) == 1 and re.search(
            r"\b(?:nhung|con|ma) (?:(?:hom )?nay|gio|bay gio) (?:da )?(?:het|khoi)(?: roi)?\s*[.!?]?\s*$",
            folded.text):
        mention = next(iter(by_code.values()))
        if mention["state"] == "present" or (mention["state"] == "unknown" and mention["temporal"] == "past"):
            mention.update(state="resolved", temporal="current")
    # Fever levels refer to one observation; a newer general denial also clears high fever.
    if "high_fever" in by_code and by_code["high_fever"]["state"] == "present" and "fever" not in by_code:
        by_code["fever"] = {**by_code["high_fever"], "code": "fever", "implied_by": "high_fever"}
    result = {**empty, "mentions": list(by_code.values()), "all_mentions": all_mentions}
    for code, mention in by_code.items():
        if mention["state"] == "present":
            result["confirmed"].append(code)
            result["intensities"][code] = mention["intensity"]
        elif mention["state"] == "absent":
            result["denied"].append(code)
        elif mention["state"] == "resolved":
            result["resolved"].append(code)
        else:
            result["unknown"].append(code)
    return result


def original_text(text, span):
    return unicodedata.normalize("NFC", text[slice(*span)]).casefold() if span else ""


def _past_mention(prefix, suffix):
    history = (DISTANT_HISTORY + r"|\b(?:tung (?:bi|mac|co|thay)|"
               r"hom qua|hom kia|hom truoc|toi qua|dem qua|bua (?:qua|truoc|kia)|hoi sang|luc truoc)\b")
    continuing = (r"\b(?:van|moi hoi sang|tu (?:bua )?(?:hom (?:qua|kia|truoc)|toi qua|dem qua|qua|kia|truoc|hoi sang|luc truoc|nam ngoai)|"
                  r"(?:hom (?:qua|kia|truoc)|bua (?:qua|truoc|kia)|toi qua|dem qua|hoi sang|luc truoc) "
                  r"(?:toi|den) (?:bay )?(?:gio|nay))\b")
    return bool(re.search(history, prefix + " " + suffix) and not re.search(continuing, prefix + " " + suffix))


def extract_symptoms(text: str) -> List[str]:
    """Backward-compatible: confirmed symptoms only."""
    return extract_symptoms_with_context(text)["confirmed"]


def visible_symptom_codes(symptoms):
    """Collapse severity aliases within one state, keeping inference codes intact."""
    codes = list(symptoms)
    return [code for code in codes if code != "fever" or "high_fever" not in codes]


def symptoms_to_vietnamese(symptoms: List[str]) -> List[str]:
    return [SYMPTOM_DISPLAY.get(code, code) for code in visible_symptom_codes(symptoms)]


def get_all_symptom_codes() -> List[str]:
    return list(SYMPTOM_KEYWORDS_RAW.keys())
