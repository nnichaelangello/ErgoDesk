import json
import os
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from local .env without overriding existing env vars."""
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def _rule_based_relevant_recommendations(summary: dict) -> dict:
    """
    Fallback analyzer: hanya memilih rekomendasi yang relevan berdasarkan metrik aktual.
    """
    ergo_sec = float(summary.get("ergonomic_seconds", 0))
    uncorr_sec = float(summary.get("uncorrected_seconds", 0))
    total_sec = max(1.0, float(summary.get("total_seconds", ergo_sec + uncorr_sec)))
    posture_changes = int(summary.get("posture_changes", 0))
    reminder_count = int(summary.get("reminder_count", 0))

    avg_angles = summary.get("avg_angles", {})
    head_angle = float(avg_angles.get("head_angle", 0))
    cva_angle = float(avg_angles.get("cva_angle", 55))
    neck_angle = float(avg_angles.get("neck_angle", 12))
    trunk_angle = float(avg_angles.get("trunk_angle", 8))
    lower_back_angle = float(avg_angles.get("lower_back_angle", 95))

    uncorr_ratio = uncorr_sec / total_sec
    hours_total = total_sec / 3600.0
    changes_per_hour = posture_changes / max(0.25, hours_total)

    recs = []

    if neck_angle > 18.0 or cva_angle < 48.0 or head_angle < -12.0:
        recs.append({
            "title": "Evaluasi posisi kepala dan leher",
            "reason": f"Rata-rata sudut leher ({neck_angle:.1f}°) dan CVA ({cva_angle:.1f}°) menunjukkan kecenderungan menunduk.",
            "priority": "high" if neck_angle > 24.0 or cva_angle < 42.0 else "medium",
            "icon": "neck",
        })

    if head_angle < -8.0 or (neck_angle > 16.0 and uncorr_ratio > 0.25):
        recs.append({
            "title": "Periksa kembali posisi monitor",
            "reason": f"Sudut kemiringan kepala rata-rata ({head_angle:.1f}°) mengindikasikan layar berpotensi terlalu rendah atau jauh.",
            "priority": "medium",
            "icon": "monitor",
        })

    if trunk_angle > 12.0 or lower_back_angle < 85.0 or lower_back_angle > 118.0:
        recs.append({
            "title": "Sesuaikan posisi duduk terhadap meja kerja",
            "reason": f"Sudut punggung/trunk ({trunk_angle:.1f}°) dan pinggul ({lower_back_angle:.1f}°) menunjukkan posisi duduk kurang tegak.",
            "priority": "high" if trunk_angle > 18.0 else "medium",
            "icon": "chair",
        })

    if changes_per_hour < 4.0 or reminder_count >= 1 or uncorr_ratio > 0.30:
        recs.append({
            "title": "Lakukan perubahan posisi secara berkala",
            "reason": f"Tercatat {posture_changes} perubahan postur dengan proporsi habitual/uncorrected {uncorr_ratio*100:.0f}% dan {reminder_count} pengingat.",
            "priority": "high" if reminder_count >= 2 else "medium",
            "icon": "break",
        })

    if not recs:
        recs.append({
            "title": "Pertahankan postur ergonomis saat ini",
            "reason": f"Proporsi duduk ergonomis mencapai {(1 - uncorr_ratio)*100:.0f}% dengan sudut leher ({neck_angle:.1f}°) dan trunk ({trunk_angle:.1f}°) terjaga baik.",
            "priority": "low",
            "icon": "check",
        })

    return {
        "source": "Biomechanical Analyzer",
        "used_llm": False,
        "summary_insight": (
            f"Dari total {int(total_sec // 60)} menit monitoring, {100*(1-uncorr_ratio):.0f}% berada pada postur ergonomis "
            f"dan {100*uncorr_ratio:.0f}% pada postur habitual/uncorrected."
        ),
        "recommendations": recs[:4],
    }


def _build_llm_prompt(summary: dict) -> str:
    return (
        "Anda adalah analis ergonomi kerja untuk software ErgoDesk.\n"
        "Analisis data numerik monitoring postur duduk berikut dan hasilkan HANYA rekomendasi yang relevan "
        "dengan nilai aktual yang terukur (pilih 1 sampai 4 rekomendasi paling relevan saja, jangan sertakan yang tidak relevan, "
        "jangan membuat diagnosis penyakit atau klaim medis).\n\n"
        f"Data Monitoring Harian:\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n\n"
        "Balas HANYA dengan JSON valid sesuai skema berikut:\n"
        '{"summary_insight": "1 kalimat ringkas objektif dalam Bahasa Indonesia berdasarkan data durasi & sudut", '
        '"recommendations": [{"title": "judul singkat aksi (mis. Periksa kembali posisi monitor)", '
        '"reason": "penjelasan singkat berbasis angka aktual dari data", '
        '"priority": "high|medium|low", "icon": "monitor|chair|neck|break|check"}]}'
    )


def _extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def analyze_daily_summary(summary: dict, groq_api_key: str = "") -> dict:
    _load_dotenv_if_present()
    api_key = (groq_api_key or os.environ.get("GROQ_API_KEY") or "").strip()
    model_name = (os.environ.get("GROQ_MODEL") or "openai/gpt-oss-20b").strip()

    if api_key:
        prompt = _build_llm_prompt(summary)
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        candidates = []
        for m in [model_name, "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]:
            if m and m not in candidates:
                candidates.append(m)

        for candidate_model in candidates:
            try:
                payload = {
                    "model": candidate_model,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": "You output strict valid JSON in Bahasa Indonesia."},
                        {"role": "user", "content": prompt},
                    ],
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=20)
                if resp.status_code == 200:
                    text = resp.json()["choices"][0]["message"]["content"]
                    parsed = _extract_json_object(text)
                    recs = parsed.get("recommendations", [])
                    if isinstance(recs, list) and len(recs) > 0:
                        return {
                            "source": f"Groq LLM ({candidate_model})",
                            "used_llm": True,
                            "summary_insight": parsed.get("summary_insight", ""),
                            "recommendations": recs[:4],
                        }
            except Exception:
                continue

    return _rule_based_relevant_recommendations(summary)
