"""Curated, empirically validated HD prompt style presets (prefix, suffix, negative)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_PROMPT_PREFIX_LENGTH = 2_048

#: Empirically validated large-format 65mm master optical quality suffix shared
#: across all 16 cinema presets so top-tier sharpness, natural skin pores, crisp
#: eye catchlights, and silky highlight roll-off come first before style grading.
_MASTER_IQ_SUFFIX = (
    "Edge-to-edge full-frame theatrical master still with no letterbox bars; "
    "pristine noise-free optical micro-contrast, lifelike natural skin pores "
    "and crisp eye catchlights, silky smooth highlight roll-off, rich finely "
    "resolved fabric and hair detail without harsh digital sharpening."
)
#: Concise high-signal master IQ negative shared by every preset on CFG runs —
#: removes coarse grain, oversharpening halos, plastic airbrushing, pitch-black
#: face murk, letterbox bars, and non-photoreal drift while staying compact.
_MASTER_IQ_NEGATIVE = (
    "letterbox, black bars, cinema bars, coarse film grain, heavy noise, "
    "oversharpened micro-noise, harsh digital sharpening, ringing halos, "
    "blotchy rough skin, plastic airbrushed skin, waxy smooth face, "
    "crushed pitch-black face, murky unreadable shadows, blurry mushy details, "
    "illustration, oil painting, watercolor, 3D render, CGI, anime, cartoon"
)


@dataclass(frozen=True)
class StructuredStyleDescription:
    """Structured cinema look fields for models with native JSON caption schemas."""

    aesthetics: str
    lighting: str
    photo: str
    medium: str = "photograph"
    color_palette: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "aesthetics": self.aesthetics,
            "lighting": self.lighting,
            "photo": self.photo,
            "medium": self.medium,
        }
        if self.color_palette:
            payload["color_palette"] = list(self.color_palette)
        return payload


@dataclass(frozen=True)
class PromptStylePreset:
    style_id: str
    label: str
    group: str
    description: str
    prefix: str
    suffix: str = ""
    negative_append: str = ""
    structured_style: StructuredStyleDescription | None = None

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.style_id,
            "label": self.label,
            "group": self.group,
            "description": self.description,
            "prefix": self.prefix,
            "suffix": self.suffix,
            "negative_append": self.negative_append,
        }


PROMPT_STYLE_PRESETS: tuple[PromptStylePreset, ...] = (
    # --- Group 1: Modern & Emotional ---
    PromptStylePreset(
        style_id="genre-modern-drama",
        label="Modern Urban Drama",
        group="Modern & Emotional",
        description=(
            "65mm large-format contemporary prestige cinema — balanced natural "
            "daylight and warm practicals, lifelike skin pores, neutral fidelity."
        ),
        prefix=(
            "Full-bleed theatrical contemporary drama cinema still shot on "
            "large-format 65mm master prime optics, extraordinary optical "
            "resolving power, lifelike human skin with subtle realistic pores "
            "and natural subsurface translucency, authentic modern architectural "
            "daylight balanced with clean practical interior lighting, refined "
            "true-to-life neutral color science."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Honest, restrained modern prestige cinema "
            "color fidelity and clean open tonal depth."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, heavy stylized color tint, "
            "neon oversaturation"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "contemporary prestige urban drama cinema, honest naturalistic modern "
                "storytelling, refined neutral color science, restrained authentic framing"
            ),
            lighting=(
                "balanced soft natural daylight harmonizing with subtle warm ambient fill, "
                "clear flattering face exposure, open shadow detail, silky highlight roll-off"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, extraordinary optical micro-contrast, lifelike natural skin "
                "pores, crisp eye catchlights, fine fabric and hair detail, noise-free "
                "theatrical sharpness"
            ),
            color_palette=("#D9D4CB", "#7F8A93", "#4B5661", "#C69D76", "#2C333A"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-romance-cinema",
        label="Romantic Love Story",
        group="Modern & Emotional",
        description=(
            "Luminous late-afternoon golden-rose daylight, flattering natural "
            "skin warmth, backlit hair rim glow, and silky shallow-focus bokeh."
        ),
        prefix=(
            "Full-bleed theatrical romance cinema still shot on large-format "
            "65mm master prime lenses at wide aperture, luminous late-afternoon "
            "warm golden-rose sunlight softly illuminating the subject's face "
            "and hair rim, flattering natural skin warmth with subtle pores, "
            "poetic shallow depth of field and silky optical bokeh, tender "
            "intimate atmosphere."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Tasteful luminous golden-rose romantic "
            "warmth, radiant gentle highlights, never garishly oversaturated."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, cold clinical blue light, "
            "harsh stark shadows, bleak desaturated mood"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "tender intimate theatrical romance cinema, poetic emotional warmth, "
                "lyrical shallow-focus storytelling, dreamy natural elegance"
            ),
            lighting=(
                "luminous late-afternoon warm golden-rose sunlight gently illuminating the "
                "face with soft glowing hair rim light, flattering radiant skin warmth, "
                "silky pastel highlight roll-off"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still at "
                "wide aperture, no letterbox bars, silky creamy optical bokeh, lifelike skin "
                "pores and sparkling eye catchlights, crisp fine hair strands, noise-free clarity"
            ),
            color_palette=("#F5D5B8", "#E3A795", "#C47D6E", "#8A6D67", "#4D3B3A"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-youth-arthouse",
        label="Youth Art-House",
        group="Modern & Emotional",
        description=(
            "Fresh airy East Asian spring-daylight art-house cinema — sky-cyan "
            "and ivory transparency, lifted clean shadows, crisp facial clarity."
        ),
        prefix=(
            "Full-bleed East Asian youth art-house cinema still captured on "
            "large-format 65mm master prime optics in bright airy spring "
            "daylight, delicate pale sky-cyan and clean ivory highlights, "
            "softly lifted clean shadows with zero heavy blacks, fresh luminous "
            "natural skin with razor-sharp eye clarity and serene poetic "
            "stillness."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Fresh breathable sky-cyan pastel daylight "
            "transparency with crisp facial clarity and zero overexposed "
            "washout."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, heavy dark shadows, murky brown cast, "
            "garish saturation, overexposed washed-out face"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "fresh airy East Asian spring-daylight youth art-house cinema, serene poetic "
                "stillness, delicate pale sky-cyan and clean ivory transparency, gentle "
                "lyrical nostalgia"
            ),
            lighting=(
                "bright breathable natural spring daylight with softly lifted clean shadows "
                "and zero heavy blacks, luminous fresh facial clarity, radiant airy "
                "highlight transparency"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, crystal-clear facial micro-detail, natural skin pores and "
                "bright crisp eyes, silky highlight control without blown washout"
            ),
            color_palette=("#EBF4F7", "#B8DCE8", "#8AB7C9", "#E5DCCB", "#6D838F"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-urban-comedy",
        label="Upscale Comedy & Life",
        group="Modern & Emotional",
        description=(
            "Bright sunlit contemporary slice-of-life cinema with lively clean "
            "natural colors, open shadow detail, and crisp cheerful polish."
        ),
        prefix=(
            "Full-bleed theatrical upscale comedy and slice-of-life cinema "
            "still photographed on large-format 65mm master prime lenses, "
            "bright cheerful sunlit warm daylight with lively crisp natural "
            "color richness, open clean shadow detail, sparkling highlight "
            "polish, vivid lifelike fabrics and radiant energetic human "
            "presence."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Crisp upbeat commercial-cinema luminance, "
            "balanced vibrant natural colors and clean sunlit clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, gloomy moody darkness, "
            "bleak grey desaturated cast, heavy noir shadows"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "bright sunlit contemporary upscale comedy and slice-of-life cinema, lively "
                "energetic human warmth, cheerful clean natural color richness, vibrant "
                "polished urban charm"
            ),
            lighting=(
                "crisp bright sunlit warm daylight with open clean shadow detail, sparkling "
                "lively highlights, upbeat high-key natural facial illumination"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, crisp commercial-cinema sharpness, vivid tactile fabrics, "
                "lifelike natural skin pores and bright eye catchlights"
            ),
            color_palette=("#F7E5B7", "#E6985C", "#4E9A9E", "#D95D52", "#3B4A59"),
        ),
    ),
    # --- Group 2: Eastern & Epic ---
    PromptStylePreset(
        style_id="genre-period-epic",
        label="Historical Period Epic",
        group="Eastern & Epic",
        description=(
            "Stately 65mm historical epic cinema — dignified architectural "
            "depth, warm lantern-gold and daylight harmony, museum-grade fabric."
        ),
        prefix=(
            "Full-bleed prestige historical period epic cinema still shot on "
            "large-format 65mm cinema prime optics, stately theatrical "
            "composition and dignified architectural depth, warm golden "
            "lantern light harmonizing with soft natural courtyard daylight, "
            "exquisitely resolved silk weave, timber grain, and stone "
            "micro-textures, refined warm amber-umber and muted jade "
            "theatrical color grading."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Dignified museum-grade historical cinema "
            "tonal warmth, luminous legible faces and rich tactile wardrobe "
            "fidelity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, sterile modern fluorescent light, "
            "garish neon tint, flat clinical snapshot"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "stately prestige historical epic cinematography, dignified classical depth "
                "and solemn poise, refined warm amber-umber and muted jade theatrical color "
                "grading"
            ),
            lighting=(
                "warm golden ambient key light harmonizing with soft overcast daylight, "
                "luminous clearly lit facial sculpting, rich open shadows, museum-grade "
                "tonal warmth"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm cinema prime still, no letterbox "
                "bars, exquisitely resolved textile weave and surface micro-texture, natural "
                "skin pores, crisp eyes, silky highlight roll-off"
            ),
            color_palette=("#C99A5B", "#8B623E", "#556B60", "#D9CBB2", "#332B24"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-wuxia-jianghu",
        label="Wuxia Martial Poetics",
        group="Eastern & Epic",
        description=(
            "Poetic Chinese wuxia cinema — drifting mountain mist and fine "
            "rain, refined ink-jade and warm bronze contrast, kinetic clarity."
        ),
        prefix=(
            "Full-bleed poetic Chinese wuxia martial-arts cinema still "
            "photographed on large-format 65mm master prime optics, "
            "atmospheric drifting mist and crisp rain-swept environmental "
            "depth, refined ink-jade, cool bamboo-slate, and warm "
            "antique-bronze color harmony, razor-sharp suspended rain "
            "droplets, flowing cloth dynamics, and sculpted natural "
            "directional light on the face."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Poetic ink-jade and warm-bronze theatrical "
            "contrast, crisp atmospheric depth and vivid tactile clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat mundane midday light, "
            "garish neon glow, plastic studio gloss"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "poetic Chinese wuxia cinema cinematography, ethereal mist-softened "
                "atmospheric depth, refined ink-jade, cool bamboo-slate, and warm "
                "antique-bronze theatrical color harmony"
            ),
            lighting=(
                "sculpted directional misty daylight cleanly illuminating the face through "
                "delicate atmospheric haze, crisp translucent highlights and open midtone "
                "clarity"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, razor-sharp crisp focus on subject and fine textures, "
                "lifelike natural skin pores and piercing sharp eyes"
            ),
            color_palette=("#3D5E58", "#74968D", "#9E8256", "#CFD8D3", "#263634"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-war-epic",
        label="War & Historical Realism",
        group="Eastern & Epic",
        description=(
            "Disciplined silver-retention historical war realism — desaturated "
            "cool-olive and slate tones, weathered textures, clear face light."
        ),
        prefix=(
            "Full-bleed prestige war-epic cinema still shot on 65mm cinema "
            "prime lenses in open overcast daylight with disciplined subtle "
            "silver-retention tonal grading, restrained desaturated "
            "cool-olive, slate-steel, and muted warm-ochre palette, crisp "
            "well-exposed facial light revealing authentic unretouched skin "
            "micro-texture and weathered fabric detail, light airborne "
            "atmospheric haze, monumental documentary gravity."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Tasteful restrained desaturated "
            "silver-olive realism with clearly lit crisp facial detail and "
            "open midtone legibility."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, vibrant candy colors, "
            "glossy fashion glamour, dreamy pastel bloom, dark underexposed face"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "monumental historical war-epic realism, disciplined subtle silver-retention "
                "tonal gravity, unglamorous authentic weathered materiality, raw documentary "
                "dignity"
            ),
            lighting=(
                "open overcast natural daylight with light airborne atmospheric haze, crisp "
                "well-exposed facial lighting keeping midtones clean and legible without "
                "murky shadows"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm cinema prime still, no letterbox "
                "bars, unretouched lifelike skin pores and weathered wool/metal texture, "
                "sharp expressive eyes, pristine optical micro-contrast"
            ),
            color_palette=("#5F6658", "#7E878B", "#9A896B", "#C7C9C4", "#363B3A"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-fantasy-epic",
        label="Live-Action High Fantasy",
        group="Eastern & Epic",
        description=(
            "Practical-set 65mm live-action fantasy epic — volumetric golden "
            "sunbeams through mist, jewel-emerald and antique-gold, zero CGI."
        ),
        prefix=(
            "Full-bleed big-budget live-action high-fantasy cinema still "
            "filmed on practical sets with large-format 65mm master prime "
            "lenses, luminous golden volumetric sunbeams breaking through "
            "delicate atmospheric mist, rich deep jewel-emerald and warm "
            "burnished-gold theatrical color harmony, authentic real-world "
            "optical physics and extraordinary tactile detail."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Grandiose 100% live-action theatrical "
            "photography with luminous volumetric light shafts and zero CGI "
            "look."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, video-game render, "
            "flat mundane everyday daylight, plastic fantasy gloss"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "big-budget practical-set live-action high-fantasy epic cinema, sweeping "
                "mythic grandeur, rich jewel-emerald and burnished antique-gold harmony, "
                "100% real-world physical craft with zero CGI look"
            ),
            lighting=(
                "luminous golden volumetric sunbeams piercing delicate atmospheric mist, "
                "radiant directional key light cleanly illuminating the subject's face and "
                "metallic/fabric details"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, real-world optical physics, lifelike skin pores, crisp eye "
                "catchlights, intricately resolved leather, stone, and textile textures"
            ),
            color_palette=("#1F5A48", "#D9A443", "#739E82", "#EBD6A7", "#1F2E2A"),
        ),
    ),
    # --- Group 3: Action, Sci-Fi & Suspense ---
    PromptStylePreset(
        style_id="genre-action-blockbuster",
        label="Action Blockbuster",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Anamorphic theatrical action cinema — tasteful steel-teal shadows "
            "vs warm amber-copper key light, subtle oval bokeh and cyan flare."
        ),
        prefix=(
            "Full-bleed high-budget theatrical action blockbuster cinema still "
            "captured on wide anamorphic cinema prime lenses, crisp "
            "high-impact kinetic optical clarity, tasteful refined steel-teal "
            "environmental shadows contrasted against warm glowing "
            "amber-copper key light on the subject, subtle elongated oval "
            "bokeh and restrained horizontal cyan flare."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Glossy theatrical blockbuster depth with "
            "tasteful steel-teal and warm-amber separation, razor-sharp focus "
            "and zero motion mud."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat neutral daylight, "
            "dull washed-out low contrast, dreamy soft blur"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "high-budget theatrical action blockbuster cinematography, crisp high-impact "
                "widescreen clarity, restrained steel-teal shadows contrasted with tasteful "
                "warm golden-amber theatrical separation"
            ),
            lighting=(
                "clean directional warm golden-amber key light sculpting the subject against "
                "cool refined steel-teal shadow tones, subtle horizontal cyan optical "
                "highlight"
            ),
            photo=(
                "full-bleed edge-to-edge anamorphic master prime cinema still, no letterbox "
                "bars, subtle elongated oval bokeh, razor-sharp focus with zero motion mud, "
                "natural true-to-life skin pores and crisp eye catchlights"
            ),
            color_palette=("#2B5E6B", "#C98B55", "#568E9B", "#DFBE92", "#22333B"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-scifi-epic",
        label="Hard Sci-Fi Cinema",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Sleek 65mm prestige hard sci-fi — cool sapphire-titanium "
            "architectural precision, balanced warm face light, crisp reflections."
        ),
        prefix=(
            "Full-bleed prestige hard sci-fi cinema still shot on large-format "
            "65mm master prime optics, monumental sleek architectural "
            "precision, cool refined sapphire-titanium and clean silver-ice "
            "ambient illumination balanced with crisp warm practical accent "
            "light on the face, ultra-clean glass, brushed metal, and fine "
            "material reflections."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Pristine futuristic 65mm optical precision, "
            "refined cool-sapphire architectural clarity and balanced facial "
            "luminance."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, rustic warm sepia cast, "
            "muddy vintage yellow, cluttered hazy blur"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "prestige hard sci-fi theatrical cinematography, ultra-clean precision tonal "
                "discipline, refined cool sapphire-titanium and crisp silver-ice color "
                "grading without altering the scene's subject"
            ),
            lighting=(
                "cool refined sapphire-ice ambient illumination balanced with clean "
                "neutral-warm facial key light keeping human skin tones natural and "
                "luminous, crisp specular clarity"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, surgical optical micro-contrast, lifelike skin pores and "
                "sharp clear eyes, pristine tonal gradation"
            ),
            color_palette=("#38618A", "#8CB3D4", "#D4DFE8", "#C8A98B", "#243242"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-mystery-thriller",
        label="Mystery & Suspense Thriller",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Controlled cool slate-teal psychological thriller lighting with "
            "crisp directional key light sculpting the face against taut depth."
        ),
        prefix=(
            "Full-bleed prestige psychological mystery thriller cinema still "
            "filmed on large-format 65mm master prime optics, controlled cool "
            "slate-teal and clean muted-graphite theatrical color grading, "
            "crisp bright directional window key light clearly illuminating "
            "the subject's eyes, skin texture, and expression against taut "
            "atmospheric cool-slate depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Controlled tense cool-slate suspense "
            "atmosphere with bright razor-clear directional facial key light "
            "and clean readable midtones."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, bright cheerful warm sunshine, "
            "garish neon pink, flat even lighting, dark dim underexposed face"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "prestige psychological mystery and suspense thriller cinema, taut "
                "architectural tension, controlled cool slate-teal and clean muted-graphite "
                "color discipline"
            ),
            lighting=(
                "crisp bright directional window key light sharply sculpting the subject's "
                "eyes, skin texture, and expression against cool atmospheric slate-teal "
                "shadow depth, clean readable midtones"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, piercing sharp iris clarity, natural lifelike skin pores, "
                "clean noise-free shadow gradation"
            ),
            color_palette=("#3E5863", "#6B838E", "#A7B5BA", "#C9A989", "#243036"),
        ),
    ),
    PromptStylePreset(
        style_id="genre-neo-noir",
        label="Modern Neo-Noir Crime",
        group="Action, Sci-Fi & Suspense",
        description=(
            "Rain-slicked blue-hour twilight crime cinema — wet street "
            "reflections, warm amber practical face key light vs cool twilight."
        ),
        prefix=(
            "Full-bleed contemporary neo-noir crime cinema still captured on "
            "large-format 65mm fast prime lenses at rain-slicked blue-hour "
            "twilight, luminous wet urban reflections, glowing warm amber "
            "streetlamp and shopfront key light brightly and cleanly sculpting "
            "the subject's face and eyes against rich cool-blue twilight "
            "architectural depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Sleek atmospheric neo-noir chiaroscuro with "
            "glowing wet street reflections and bright razor-clean sculpted "
            "face illumination."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, flat bright midday sun, "
            "pale pastel low contrast, dark muddy dim face"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "contemporary urban neo-noir crime cinematography at luminous blue-hour "
                "twilight, sleek cool cobalt-blue shadow depth paired with warm amber "
                "practical highlights"
            ),
            lighting=(
                "bright clean warm amber key light sculpted onto the subject's face and eyes "
                "against open readable cobalt-blue twilight shadows, crisp specular sheen "
                "and zero muddy underexposure"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm fast prime cinema still, no "
                "letterbox bars, crisp eye catchlights, lifelike skin pores, silky "
                "noise-free shadow and highlight roll-off"
            ),
            color_palette=("#27496B", "#D99A4E", "#5A7E9E", "#EBD09B", "#223447"),
        ),
    ),
    # --- Group 4: Auteur Directors ---
    PromptStylePreset(
        style_id="director-zhang-yimou",
        label="Zhang Yimou · Sculptural Color",
        group="Auteur Directors",
        description=(
            "Monumental Chinese art-cinema visual grandeur — disciplined "
            "lacquer-crimson and lantern-gold vs deep slate-jade architecture."
        ),
        prefix=(
            "Full-bleed monumental Chinese art-cinema still inspired by Zhang "
            "Yimou's sculptural color cinematography, shot on large-format "
            "65mm master prime lenses, bold disciplined theatrical color "
            "contrast blending rich lacquer-crimson and glowing lantern-gold "
            "accents against deep slate-jade architectural shadow depth, "
            "luminous translucent light wrapping silk and mist with painterly "
            "grandeur."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable Zhang Yimou sculptural "
            "crimson-gold-and-jade theatrical color mastery, monumental "
            "composition and museum-grade sharpness."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, plain dull flat daylight, "
            "muddy washed-out beige, casual handheld snapshot"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "monumental Chinese art-cinema inspired by Zhang Yimou's sculptural color "
                "cinematography, bold disciplined theatrical color contrast blending rich "
                "lacquer-crimson highlights and warm lantern-gold luminance against deep "
                "slate-jade tonal depth"
            ),
            lighting=(
                "luminous theatrical golden-warm key light sculpted cleanly across the face "
                "with rich crimson-warm tonal accents and deep slate-jade shadow depth, "
                "vivid open midtones"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, painterly museum-grade sharpness, intricately resolved "
                "textures, natural skin pores and expressive crisp eyes"
            ),
            color_palette=("#A82828", "#DCA443", "#32524F", "#DEC7A4", "#2B2220"),
        ),
    ),
    PromptStylePreset(
        style_id="director-wes-anderson",
        label="Wes Anderson · Pastel Symmetry",
        group="Auteur Directors",
        description=(
            "Dead-center planar symmetrical live-action framing with sunlit "
            "buttercream, coral-peach, pale mint, and powder-blue design."
        ),
        prefix=(
            "Full-bleed dead-center symmetrical live-action cinema still "
            "inspired by Wes Anderson's storybook production design, "
            "photographed on large-format 65mm master prime lenses, precision "
            "planar architectural symmetry, curated sunlit warm pastel palette "
            "of buttercream yellow, muted coral-peach, pale mint-sage, and "
            "soft powder blue, crisp luminous front-lighting."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable centered symmetrical framing, "
            "tasteful sunlit storybook pastel color harmony and crystal-sharp "
            "live-action clarity."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, dark moody shadows, "
            "muddy gritty realism, asymmetrical tilted handheld chaos"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "dead-center planar symmetrical live-action cinema inspired by Wes "
                "Anderson's storybook production design, meticulous geometric framing, "
                "curated whimsical vintage-pastel set harmony"
            ),
            lighting=(
                "crisp bright sunlit front-balanced daylight with soft open shadows, clean "
                "luminous pastel fidelity across every surface and natural bright skin "
                "illumination"
            ),
            photo=(
                "full-bleed edge-to-edge large-format 65mm master prime cinema still, no "
                "letterbox bars, crystal-sharp deep plane-of-focus clarity, lifelike skin "
                "pores, crisp architectural lines and tactile fabrics"
            ),
            color_palette=("#F3D999", "#E89886", "#A7D3C5", "#9EC4DF", "#7B5E4E"),
        ),
    ),
    PromptStylePreset(
        style_id="director-wong-kar-wai",
        label="Wong Kar-wai · 90s HK 35mm",
        group="Auteur Directors",
        description=(
            "Refined 1990s Hong Kong auteur cinema — lush emerald-jade "
            "ambience, warm tungsten-amber face light, subtle red-orange glow."
        ),
        prefix=(
            "Full-bleed 1990s Hong Kong auteur cinema still inspired by Wong "
            "Kar-wai, shot with fast vintage cinema primes at supreme optical "
            "clarity, tasteful rich emerald-jade ambient color tone paired "
            "with glowing warm tungsten-amber practical light illuminating the "
            "subject's face, delicate subtle red-orange optical halation "
            "around bright lights, intimate romantic shallow depth."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Refined nostalgic emerald-jade and glowing "
            "warm-amber Wong Kar-wai color poetry with sharp expressive eyes "
            "and luminous face key light."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, sterile neutral daylight, "
            "flat clinical white balance, cold lifeless lighting"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "1990s Hong Kong auteur romantic cinematography inspired by Wong Kar-wai, "
                "refined lush emerald-jade ambient color grading paired with intimate warm "
                "tungsten nostalgia and subtle red-amber halation"
            ),
            lighting=(
                "clean natural warm tungsten key light illuminating the subject's face "
                "clearly against tasteful emerald-jade shadow ambience, open readable "
                "midtones and gentle optical bloom around highlights"
            ),
            photo=(
                "full-bleed edge-to-edge fast vintage cinema prime still at supreme optical "
                "clarity, no letterbox bars, shallow intimate depth of field, sharp "
                "expressive eyes, lifelike natural skin pores, zero coarse noise"
            ),
            color_palette=("#2E6659", "#D99F59", "#B85A4B", "#6B9488", "#233631"),
        ),
    ),
    PromptStylePreset(
        style_id="director-villeneuve",
        label="Denis Villeneuve · Monumental",
        group="Auteur Directors",
        description=(
            "Colossal minimalist IMAX 65mm scale — hushed atmospheric mist, "
            "sculpted light, disciplined sand-ochre and misty-slate restraint."
        ),
        prefix=(
            "Full-bleed colossal minimalist sci-fi and epic cinema still "
            "inspired by Denis Villeneuve's IMAX cinematography, captured on "
            "65mm large-format master prime lenses, serene monumental "
            "architectural scale and vast spatial stillness, sculpted soft "
            "directional light cutting through delicate atmospheric mist, "
            "disciplined restrained sand-ochre, warm travertine, and cool "
            "misty-slate color grading."
        ),
        suffix=(
            f"{_MASTER_IQ_SUFFIX} Unmistakable Villeneuve monumental scale, "
            "serene sand-and-slate tonal restraint and supreme IMAX 65mm "
            "optical precision."
        ),
        negative_append=(
            f"{_MASTER_IQ_NEGATIVE}, garish saturated rainbow colors, "
            "busy cluttered framing, cheap glossy neon"
        ),
        structured_style=StructuredStyleDescription(
            aesthetics=(
                "colossal minimalist IMAX epic cinema inspired by Denis Villeneuve, serene "
                "monumental architectural scale, vast contemplative spatial stillness, "
                "disciplined sand-ochre, warm travertine, and misty-slate restraint"
            ),
            lighting=(
                "sculpted soft directional sunlight cutting through delicate monumental "
                "atmospheric mist, clean well-exposed facial light with vast gentle tonal "
                "depth"
            ),
            photo=(
                "full-bleed edge-to-edge large-format IMAX 65mm master prime cinema still, "
                "no letterbox bars, supreme edge-to-edge optical precision, lifelike skin "
                "pores, crisp eyes, fine stone and fabric texture"
            ),
            color_palette=("#C4A478", "#8C7456", "#6D7C84", "#DFCEB4", "#3B3E3F"),
        ),
    ),
)

PROMPT_STYLE_BY_ID: dict[str, PromptStylePreset] = {
    preset.style_id: preset for preset in PROMPT_STYLE_PRESETS
}
PROMPT_STYLE_CHOICES: frozenset[str] = frozenset(
    {"off", "custom", *PROMPT_STYLE_BY_ID}
)


def validate_prompt_style(style_id: str, custom_prefix: str = "") -> None:
    if not isinstance(style_id, str):
        raise ValueError("prompt_style must be a string")
    if not isinstance(custom_prefix, str):
        raise ValueError("prompt_prefix must be a string")
    if style_id not in PROMPT_STYLE_CHOICES:
        choices = ", ".join(sorted(PROMPT_STYLE_CHOICES))
        raise ValueError(f"prompt_style must be one of: {choices}")
    if len(custom_prefix) > MAX_PROMPT_PREFIX_LENGTH:
        raise ValueError(
            f"prompt_prefix must be at most {MAX_PROMPT_PREFIX_LENGTH} characters"
        )


def resolve_prompt_prefix(style_id: str, custom_prefix: str = "") -> str:
    if not style_id or style_id == "off":
        return ""
    if style_id == "custom":
        return custom_prefix.strip()
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.prefix.strip() if preset is not None else ""


def resolve_prompt_suffix(style_id: str) -> str:
    if not style_id or style_id in {"off", "custom"}:
        return ""
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.suffix.strip() if preset is not None else ""


def resolve_prompt_negative_append(style_id: str) -> str:
    if not style_id or style_id in {"off", "custom"}:
        return ""
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.negative_append.strip() if preset is not None else ""


def resolve_structured_style(style_id: str) -> StructuredStyleDescription | None:
    if not style_id or style_id in {"off", "custom"}:
        return None
    preset = PROMPT_STYLE_BY_ID.get(style_id)
    return preset.structured_style if preset is not None else None


def apply_prompt_style(prompt: str, style_id: str, custom_prefix: str = "") -> str:
    prefix = resolve_prompt_prefix(style_id, custom_prefix)
    suffix = resolve_prompt_suffix(style_id)
    body = prompt.strip()
    if not prefix and not suffix:
        return prompt
    if not body:
        return " ".join(part for part in (prefix, suffix) if part)
    result = body
    if prefix and not result.casefold().startswith(prefix.casefold()):
        result = f"{prefix} {result}"
    if suffix and not result.casefold().endswith(suffix.casefold()):
        result = f"{result} {suffix}"
    return result


def apply_prompt_prefix(prompt: str, style_id: str, custom_prefix: str = "") -> str:
    return apply_prompt_style(prompt, style_id, custom_prefix)


def apply_prompt_negative_append(negative_prompt: str, style_id: str) -> str:
    addition = resolve_prompt_negative_append(style_id)
    if not addition:
        return negative_prompt
    base = negative_prompt.strip()
    if not base:
        return addition
    if addition.casefold() in base.casefold():
        return base
    separator = " " if base.endswith((",", ";")) else ", "
    return f"{base}{separator}{addition}"


def prompt_style_options() -> list[dict[str, Any]]:
    return [preset.as_json() for preset in PROMPT_STYLE_PRESETS]
