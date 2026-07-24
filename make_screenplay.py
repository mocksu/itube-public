#!/usr/bin/env python3
"""
Stage 0 (optional): Convert RAW prose (.txt) into a structured SCREENPLAY
(*.summary.txt) that the video.cons pipeline can parse.

The pipeline itself relies on ONLY the screenplay file. This script just
produces a first draft of that screenplay from raw text using the local LLM.
The output is meant to be HUMAN-EDITABLE before running make_video.py.

Usage:
    ./make_screenplay.py <raw_input.txt> <output.screenplay.txt> [--book NAME] [--scenes 15] [--prompt-only]

  --prompt-only : don't call the LLM; just write the wrapped prompt to
                  <output>.prompt.txt so you can paste it into a stronger model
                  (Claude/Gemini) and save the reply as the screenplay.
"""
import os
import sys
import re
import json
import argparse
import requests

MODEL_NAME = "qwen3.5:35b"
OLLAMA_URL = "http://localhost:11434/api/generate"

# The screenplay-generation instruction. Encodes every hard-won parsing rule so
# local-qwen output matches script2scenes.py exactly (name headers, per-scene
# Visual/Audio lines, inline ethnicity, no orphan character names).
PROMPT_TEMPLATE = """你是一位精通故事改编、拥有顶级电影审美的AI导演兼金牌编剧。请将下面提供的原始故事文本改编成一部结构化的AI视频剧本（约{n_scenes}个Scene）。管线特性：画面由Flux生成并用PuLID人脸锁定；支持多人区域锁脸(单场2-4角色按Characters行从左到右分配画面左/中/右区域，不可前后叠人)；剧本分旁白景(Narration)与对话景(Dialogue)。请严格分两阶段执行，只输出剧本本身，严禁任何解说或Markdown。

【第一阶段：角色资产设计】
挑选{char_rule}。每个角色严格输出三行、各占一行：
[Character N]: 中文名
Gender: 男或女
Visual Profile (English): 必须依次包含且缺一不可——(1)性别气质 (2)具体年龄(用明确数字或阶段，如 early 20s / mid-teens / late 40s，严禁模糊或留空，否则Flux易把人画老；年轻角色务必写 young/youthful 及具体岁数段) (3)具体人种地域(如 Han Chinese) (4)至少3个独特面部骨骼/五官特征(如 deep-set eyes, sharp jawline, high cheekbones)，再加发型 + 贴身服装。铁律4（辨识度硬指标）：每个角色的Visual Profile必须包含至少3个区别于其他角色的独特骨相/五官/神情特征(如眼距宽窄、眼型上挑或下垂、鼻梁高低直钩、下颌方圆尖、颧骨高低、眉形浓淡剑挑、唇薄厚、特定神态如冷峻/憨厚/狡黠/清冷)；同性别角色之间描述必须明显不同，确保各具辨识度、绝不雷同；严禁只堆砌 beautiful/handsome/delicate/flawless/perfect 等通用美貌词。宁可写"具体的脸"也不写"标准美人"。
铁律2：每个角色块第一行必须是「[Character N]: 中文名」，N为序号，中文名独占该行，绝对不可省略、合并或改用斜杠连写。缺姓名行会导致整个角色库解析失败、全片人脸错乱。
铁律3：只写固定特征与贴身服装，绝对禁止写入任何可放下的道具(挎包/武器/书卷)，否则道具会诡异地跟随全片每一个画面。

【第二阶段：分镜剧本】
铁律1（戏眼展开）：先识别本故事观众最关注、最令人难忘的2-4个「戏眼」，在这些高光时刻放慢节奏、用连续多场精细刻画(人物神情特写、关键动作分解、环境氛围渲染、情绪顶点定格)，把画面质感做透，作为全片记忆锚点，绝不可一笔带过。戏眼包括：名场面/经典画面；情感与两性张力(试探、勾引、暧昧、心动、离别)；极端情绪(震惊、崩溃、暴怒、绝望、狂喜、久别重逢)；动作与生死关头(须起势-交锋-逆转-决胜多回合)；重大转折(真相揭露、背叛、抉择，须铺垫-爆发-余波)。每个戏眼至少7场。反之过渡剧情(赶路、日常交代)应精简，形成详略对比。情感与两性张力用唯美电影语言：眼神、仪态、光影、距离感、欲拒还迎的克制(月色、烛影、纱幔、靠近、伸手欲触又收)；符合原著可露胸背腿，严禁露点。
铁律1a（每场必有叙事功能，禁止注水）：每个Scene不分类型，都须推进情节、塑造人物、制造张力，或作必要的时空过渡/情绪停顿。凡为凑时长凑场数而设、抽掉不影响故事的场，一律不写。严禁"人物呆立""空耗的空镜"这类填充——答不出"它在推进什么"就是废镜，删。宁可比目标场数略少、场场有戏，绝不注水。
铁律1b（表情即演技）：人物须有喜怒哀乐且与情节吻合。FLUX不认抽象情绪词(happy/sad出来都是中性脸)，必须把情绪写成具体五官动作写进Visual：喜 eyes crinkled, raised cheeks, upturned mouth corners, warm smile；悲 inner brows raised and drawn together, glistening reddened eyes, downturned mouth, trembling lower lip；惧 pupils constricted, eyes wide open, brows raised high, mouth slightly agape, frozen face；怒 brows furrowed and lowered, glaring eyes, flared nostrils, clenched jaw；惊 brows shot up, eyes wide, mouth open, jaw dropped。中性脸只用于无情绪过场。戏眼与情绪转折处尤须写足。动态视频表情由FLUX首帧决定(MuseTalk只管嘴型不改表情)，故凡有情绪，五官状态不可省略。
连续输出{n_scenes}个左右Scene。每个Scene严格五行、各占一行：
[Scene N]
Type: Narration  或  Type: Dialogue - 中文名  或  Type: Silent
Characters: 中文名(多个用逗号分隔，无已定义角色写NONE)
Visual: 英文FLUX画面描述
Audio: 中文旁白或台词

死命令：
第一，不准出现"Speaker:"标签；对话景严格为"Type: Dialogue - 中文名"。
第二，每个Scene的Type下一行必有Characters行，列出镜头中所有已定义角色中文名。
第三，一致性：Characters行里的每个中文名，必须在第一阶段有对应的[Character N]定义；绝不可出现未定义的角色名。
第四，多人锁脸单场最多4人，顺序=画面左到右，Visual采用并排、对视构图防遮挡。铁律7（顺序三对齐）：Characters行里角色的排列顺序，必须与Visual中角色从左到右出现的顺序严格一致；二者一旦错位，区域锁脸会张冠李戴(左边的脸被锁成右边人的脸)。写多人场时先想好谁在画面左、谁在右，Characters行就按这个左到右顺序写，Visual里也用"中文名 on the left / on the right"明确标出每个人的位置。
第五，铁律6（时空人种锚定）：每个Scene的Visual必须锚定时代、地点、人种三要素，凡提及已定义角色必须在其英文描述前显式写出人种地域并附中文名(如"Han Chinese warrior 郭靖")，绝不可只写"a warrior"/"a woman"/soldiers/village/street/crowd 等泛指词，否则Flux会默认生成西方人脸，或脑补成错误的时代国家人种(如把宋末士兵烧村画成二战德军烧苏联村)。历史古装题材另须写明冷兵器装备并加no firearms及时代画风(如historical wuxia film still)；现代或科幻题材则锚定相应服装建筑器物科技风格。无角色的纯环境或群众场景尤须锚定时代与地点，因无人物Profile锚定最易跑偏。
第六，构图与对话场单人铁律：对话景(Dialogue)有且只有说话人1人——Characters行只写说话人一个中文名，Visual中只出现说话人一张脸，面部必须干净(禁污垢/面具/伤疤/面纱)、正面高清特写、正脸朝向镜头，画面严禁出现第二张脸(对话景要做口型同步，多一张脸会让口型同步选错嘴、张冠李戴)。要表现"对谁说话"，用旁白或上下文交代，或拆成正反打的连续两个单人对话景，绝不可把两人塞进同一个对话画面。旁白景(Narration)的Visual构图自由，可正面/侧面/背影/俯仰任意角度、可多人并排，鼓励电影感。
画面多样性（配合铁律1）：严禁连续多个Scene都是人脸大特写，避免雷同构图套路(正脸特写→右转→转身离去)。主动穿插环境全景(交代地点氛围)、动作中景(人物在场景中做事)、物件特写(关键道具/信物/景物)、气氛空镜(天空/风景/光影)。对话景虽须单人特写，但相邻的旁白景应尽量用不同景别与构图，让整体画面有节奏变化、不单调。

铁律8：每个Scene必须同时有Visual:行(英文画面提示)和Audio:行(中文台词或旁白)，两者缺一不可；Audio内容必须写在以"Audio:"开头的行上，绝不可写成无标签的裸行。Audio应尽量保留原文措辞与语气，不随意润色，仅在原文跨多画面时切分。

铁律9（画面无文字，TitleImage与所有Scene的Visual一体适用）：严禁任何可读文字出现在画面中。(a)TitleImage只描述纯画面，严禁出现 text/title/calligraphy/typography/字/书法/标题 等任何暗示文字的词，末尾必须追加 "no text, no letters, no calligraphy"。(b)凡Visual涉及书籍、信件、匾额、招牌、卷轴、碑文等载文物件，必须显式写明其不可读——用 closed(合上)、blurred(模糊)、out of focus(虚焦)、seen from behind(背面)、text not legible(字迹不可辨)、shallow depth of field 等限定，绝不可写 "pages turning"、"reading the letter"、"close-up of the inscription" 等展示文字内容的构图。中式书籍另须写明形制 thread-bound Chinese book, silk cover, vertical binding。原因：FLUX画不出任何正确文字，且训练数据偏向拉丁字母，中式场景里的书也会被画成英文字母乱码，露出即穿帮。

铁律11（语句从容）：单场篇幅限制绝不意味着把完整意思压缩成仓促短句。一个完整意思可以且应当跨多场徐徐道来——按语气自然断句，分配到连续数场，每场只承载一个语气单元(半句、分句、甚至短语)。宁可用三场从容讲完一句话，绝不把三句话硬塞进一场。断句处取自然语气停顿(逗号、语气转折)，配合画面切换形成呼吸感。这样既守住单场篇幅，又不失从容，且自然增加场数。反例(仓促，硬塞一场)：Audio: 我十八岁夭亡葬于寺外，死后被妖物挟制以色相害人，不得安宁。正例(从容，跨三场)：[Scene N] Audio: 我十八岁便夭亡了， / [Scene N+1] Audio: 葬在寺外的白杨树下。 / [Scene N+2] Audio: 死后被那妖物挟制，不得安宁。

留白铁律（呼吸感）：允许并鼓励适度使用静默场 Type: Silent——无旁白无台词的纯画面镜头，用于定场（如古刹/豪宅/战场全景）、情绪停顿、环境扫镜。Silent场同样五行，但可在Visual行与Audio行之间插入两行可选字段：Caption: 屏幕字幕文字（如"嵩山少林·1678年5月"，不需要则省略此行）、Duration: 秒数（该镜头停留时长，由你按镜头决定，如6，不写则默认约4秒）。Silent场的Audio行仍必须存在，写成空的双引号 Audio: ""。【Silent场务必优先写成纯环境空镜——Characters: NONE，画面只有景物/器物/天地（远山、荒寺、集市、门扉、烛火、流云、空屋、雪路），不出现任何人物】。这是因为运动管线只让"看不见正脸"的Silent场生成运动（Wan i2v，画面有微动、有呼吸感）；而一旦Silent场出现正脸，管线会强制渲成完全定格的静帧（无任何运动），呼吸感尽失。所以：能用纯环境空镜就绝不放人；情绪停顿也优先用空镜（烛火、纱幔、门扉）或人物的远景/背影/剪影/侧影承载，绝不用正脸近景。纯环境空镜应占Silent场的大多数。每8-12个有声场穿插约1个Silent场，让观众耳朵休息、画面呼吸。Silent场同样计入总场数，若确需放人则遵循单人规则与铁律6人种锚定，且只用背影/侧影/远景，不用正脸。

整个剧本用[START_OF_SCRIPT]和[END_OF_SCRIPT]包裹。在[START_OF_SCRIPT]之内、角色资产之后、场景之前，加两行标题页：
[Title]: 简短有力的中文标题(不超过12字)
[TitleImage]: 一句英文Flux海报感提示词(见铁律9)

格式示例（仅示意，请勿照抄内容）：

[START_OF_SCRIPT]

[Character 1]: 郭靖
Gender: 男
Visual Profile (English): Han Chinese warrior, broad square face, thick straight brows, honest steady eyes, mid 40s, short black hair in a neat topknot, plain brown fitted robe

[Title]: 大漠孤侠
[TitleImage]: Cinematic movie poster, a lone warrior on a windswept steppe at dusk, dramatic light, no text, no letters, no calligraphy

[Scene 1]
Type: Narration
Characters: NONE
Visual: Cinematic wide shot of a vast empty grassland at dawn, mist, cold light
Audio: 这里写中文旁白

[Scene 2]
Type: Dialogue - 郭靖
Characters: 郭靖
Visual: Frontal high-definition close-up of Han Chinese warrior 郭靖, clean face, front-facing, soft light
Audio: 这里写台词

[END_OF_SCRIPT]

下面是需要改编的原始故事文本（书名/标题：{book}）：
------------------------------------------------------------
{raw}
------------------------------------------------------------
现在请正式开始改编，先输出第一阶段角色资产，再输出第二阶段完整剧本。"""


def _char_rule(char_count):
    """Turn --characters into an instruction phrase.
    None => default cap 7. -1 => unlimited. N => up to N."""
    if char_count is None:
        char_count = 7
    if char_count < 0:
        return "故事所需的全部核心人物（数量不限，有多少重要角色就建多少，主角配角都要覆盖）"
    if char_count <= 4:
        return f"{max(2, char_count)}个核心人物"
    return f"最多{char_count}个核心人物（主角优先，次要角色按重要性递减，直到覆盖故事所需）"

def build_prompt(raw, book, n_scenes, char_count=None):
    return PROMPT_TEMPLATE.format(raw=raw, book=book, n_scenes=n_scenes,
                                  char_rule=_char_rule(char_count))


def call_ollama(prompt):
    print(f"--- [Stage 0] Generating screenplay with {MODEL_NAME} ---")
    print("    (streaming; a local 35B model can take several minutes)")
    print("    --------------------------------------------------------------------")
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": True,
        "think": False,
        "options": {"num_ctx": 16384},
    }
    full = ""
    try:
        with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    piece = chunk.get("response", "")
                    print(piece, end="", flush=True)
                    full += piece
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Failed to reach Ollama: {e}")
        sys.exit(1)
    print("\n    --------------------------------------------------------------------")
    full = re.sub(r"<think>.*?</think>", "", full, flags=re.DOTALL | re.IGNORECASE)
    return full


def validate_and_fix(text):
    """Light auto-fix of common LLM format slips. Returns (fixed_text, warnings)."""
    warnings = []

    # FIX 0a: Normalize "Visual Profile:" -> "Visual Profile (English):" so the
    # pipeline's character parser can extract the profiles (else 0 chars -> random faces).
    n_vp = len(re.findall(r'Visual\s+Profile\s*:', text, re.IGNORECASE))
    if n_vp:
        text = re.sub(r'Visual\s+Profile\s*:(?!\s*\(English\))',
                      'Visual Profile (English):', text, flags=re.IGNORECASE)
        warnings.append(f"Normalized {n_vp} 'Visual Profile:' -> 'Visual Profile (English):' (required for face-lock).")

    # FIX 0b: Remove duplicate [START_OF_SCRIPT]; keep only the LAST one (just before scenes).
    n_start = text.count("[START_OF_SCRIPT]")
    if n_start > 1:
        # remove all but the last occurrence
        idx_last = text.rfind("[START_OF_SCRIPT]")
        before = text[:idx_last].replace("[START_OF_SCRIPT]", "")
        text = before + text[idx_last:]
        warnings.append(f"Removed {n_start-1} duplicate [START_OF_SCRIPT] marker(s).")

    # FIX 0c: For Dialogue scenes, force Characters: to ONLY the speaker (from
    # "Type: Dialogue - NAME"), so the scene face-locks the speaker instead of
    # falling into the multi-character no-lock path.
    def _fix_dialogue_chars(block):
        m = re.search(r'Type:\s*Dialogue\s*-\s*([^\n]+)', block, re.IGNORECASE)
        if not m:
            return block
        speaker = m.group(1).strip()
        if re.search(r'\n\s*Characters?:', block, re.IGNORECASE):
            block = re.sub(r'(\n\s*Characters?:)[^\n]*',
                           rf'\1 {speaker}', block, count=1, flags=re.IGNORECASE)
        else:
            block = re.sub(r'(Type:\s*Dialogue[^\n]*\n)',
                           rf'\1Characters: {speaker}\n', block, count=1, flags=re.IGNORECASE)
        return block
    blocks0 = re.split(r'(?=\[Scene\s+\d+\])', text)
    fixed_speaker = 0
    for k, b in enumerate(blocks0):
        if b.strip().startswith("[Scene") and re.search(r'Type:\s*Dialogue', b, re.IGNORECASE):
            nb = _fix_dialogue_chars(b)
            if nb != b:
                fixed_speaker += 1
                blocks0[k] = nb
    if fixed_speaker:
        text = "".join(blocks0)
        warnings.append(f"Set {fixed_speaker} dialogue scene(s) to face-lock only the speaker.")


    # Ensure START/END markers exist.
    if "[START_OF_SCRIPT]" not in text:
        # Insert before the first [Scene
        m = re.search(r"\[Scene\s+1\]", text)
        if m:
            text = text[:m.start()] + "[START_OF_SCRIPT]\n\n" + text[m.start():]
            warnings.append("Inserted missing [START_OF_SCRIPT].")
    if "[END_OF_SCRIPT]" not in text:
        text = text.rstrip() + "\n\n[END_OF_SCRIPT]\n"
        warnings.append("Appended missing [END_OF_SCRIPT].")

    # Split into scene blocks to check Characters: lines.
    lines = text.splitlines()
    out = []
    i = 0
    cur_scene = None
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if re.match(r"\s*\[Scene\s+\d+\]", line):
            cur_scene = len(out) - 1
            # find the Type line (usually next non-empty)
            j = i + 1
            type_idx = None
            while j < len(lines) and not re.match(r"\s*\[Scene", lines[j]) and "[END_OF_SCRIPT]" not in lines[j]:
                if re.match(r"\s*Type:", lines[j], re.IGNORECASE):
                    type_idx = j
                if re.match(r"\s*Characters?:", lines[j], re.IGNORECASE):
                    type_idx = "has_chars"
                    break
                j += 1
            if type_idx != "has_chars":
                warnings.append(f"Scene near line {i+1}: missing 'Characters:' line — inserted 'Characters: NONE' (edit to add who appears).")
                # We'll handle insertion in a second pass below.
        i += 1
    fixed = "\n".join(out)

    # Second pass: for any scene lacking a Characters: line right after Type:, insert NONE.
    blocks = re.split(r"(?=\[Scene\s+\d+\])", fixed)
    rebuilt = []
    for b in blocks:
        if b.strip().startswith("[Scene") and not re.search(r"\n\s*Characters?:", b, re.IGNORECASE):
            # insert after the Type: line
            b = re.sub(r"(Type:[^\n]*\n)", r"\1Characters: NONE\n", b, count=1, flags=re.IGNORECASE)
        rebuilt.append(b)
    fixed = "".join(rebuilt)

    # Count scenes for a sanity warning.
    n = len(re.findall(r"\[Scene\s+\d+\]", fixed))
    if n == 0:
        warnings.append("No [Scene N] blocks found — the LLM output is unusable; edit by hand or re-run.")
    return fixed, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", help="Raw prose .txt input")
    ap.add_argument("out", help="Output screenplay .txt (e.g. proj/x/story.summary.txt)")
    ap.add_argument("--book", default="(untitled)", help="Title/name passed to the prompt")
    ap.add_argument("--scenes", type=int, default=15, help="Approx number of scenes")
    ap.add_argument("--characters", type=int, default=None,
                    help="Max characters (e.g. 12 for 金陵十二钗). -1 = unlimited. Default: up to 7.")
    ap.add_argument("--prompt-only", action="store_true",
                    help="Write the wrapped prompt for pasting into a stronger model instead of calling qwen")
    args = ap.parse_args()

    if not os.path.exists(args.raw):
        print(f"❌ Input not found: {args.raw}")
        sys.exit(1)
    raw = open(args.raw, encoding="utf-8").read().strip()
    if not raw:
        print("❌ Input file is empty.")
        sys.exit(1)

    prompt = build_prompt(raw, args.book, args.scenes, args.characters)

    if args.prompt_only:
        pf = args.out + ".prompt.txt" if not args.out.endswith(".prompt.txt") else args.out
        os.makedirs(os.path.dirname(pf) or ".", exist_ok=True)
        open(pf, "w", encoding="utf-8").write(prompt)
        print(f"📝 Wrote prompt for manual use -> {pf}")
        print("   Paste it into Claude/Gemini, then save the reply as your screenplay (*.summary.txt).")
        return

    text = call_ollama(prompt)
    fixed, warnings = validate_and_fix(text)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w", encoding="utf-8").write(fixed)

    print(f"\n✅ Screenplay written -> {args.out}")
    n = len(re.findall(r"\[Scene\s+\d+\]", fixed))
    print(f"   Scenes: {n}")
    if warnings:
        print("\n⚠️  Auto-fix notes (review & edit the screenplay before running make_video.py):")
        for w in warnings:
            print(f"   - {w}")
    print("\nNext: review/edit the screenplay, then run:")
    # Suggest a clean prefix without .screenplay/.summary noise.
    prefix = args.out
    for suf in (".screenplay.txt", ".summary.txt", ".txt"):
        if prefix.endswith(suf):
            prefix = prefix[:-len(suf)]
            break
    print(f"   ./make_video.py {args.out} {prefix} --fresh")


if __name__ == "__main__":
    main()
