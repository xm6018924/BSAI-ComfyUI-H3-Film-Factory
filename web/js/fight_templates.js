/**
 * BSAI H3 Film Factory - Fight / Combat Move Prompt Template Library
 * 招式来源：B站 BV188mgzJECA《V1.5.1 全能打斗工作台》(317 特效参考图 + 火影动作包 + 电影级运镜)
 * 口径对齐本地 H3 六段式提示词：subject_definitions / summary / retention_analysis /
 * detailed_description / overall_soundscape / non_diegetic_music。
 *
 * 占位符约定：<Subject 1> = 进攻方，<Subject 2> = 防守/受击方，接入时按角色档案全称替换。
 * 触发词（写在 detailed_description: 之后）：
 *   prfight1            普通战斗
 *   prfight1, prfin1    终结 / 击倒 / KO / 打趴
 *   prfight1, prfin1, prslow1  慢镜终结（最后一击命中瞬间短暂慢动作后恢复常速）
 *
 * 与 window.H3_FILM_TEMPLATES 同构：categories[].templates[]{id,name,prompt}，
 * 额外字段 cn（中文名）、tag（招式类别）、trigger（触发词）。
 * 若已加载 film_templates.js，本文件会把这些分类自动合并进 H3_FILM_TEMPLATES。
 */

window.H3_FIGHT_TEMPLATES = {
  version: "1.0.0",
  source: "BV188mgzJECA V1.5.1 全能打斗工作台",
  categories: [
    {
      id: "ninja",
      name: "Ninja Arts Pack",
      name_en: "火影忍术动作包",
      icon: "🥷",
      templates: [
        {
          id: "nin_rashomon",
          name: "Rashomon Gates (Summon Defense)",
          cn: "五重罗生门",
          tag: "通灵·防御",
          preview: "fight_nin_rashomon.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Rashomon Gates] <Subject 1> slams both palms together and summons five massive dark wooden Rashomon gates that rise vertically out of the cracked ground in a row between <Subject 1> and the incoming assault; heavy timber panels slam upright one after another with dust and debris bursting outward. The gates brace the impact, wood splintering and bucking under the strike, while <Subject 1> stays steady behind the defensive line. Clear summoning trajectory, solid material weight, environmental dust and debris feedback."
        },
        {
          id: "nin_great_fire_annihilation",
          name: "Great Fire Annihilation (Fire Wall)",
          cn: "豪火灭却",
          tag: "火遁·大火壁",
          preview: "fight_nin_great_fire_annihilation.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Great Fire Annihilation] <Subject 1> draws in a deep breath and exhales a gigantic roaring wall of orange-red fire that surges forward across the ground in a broad fan-shaped wave; flames roll outward with scorching embers and heated air distortion, sweeping toward <Subject 2>'s position. The fire front reads as a continuous pressure wave, lighting up the scene in warm firelight, debris and sparks lifting off the ground ahead of the blaze."
        },
        {
          id: "nin_phoenix_shuriken",
          name: "Phoenix Sage Fire Shuriken",
          cn: "凤仙花爪红",
          tag: "火遁·火焰手里剑",
          preview: "fight_nin_phoenix_shuriken.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Phoenix Fire Shuriken] <Subject 1> hurls a spread of several flame-wreathed shuriken that arc through the air in separate fiery trajectories, each trailing a curling ribbon of red-orange flame; the blazing projectiles fan out and streak toward <Subject 2> from multiple angles. Individual projectiles keep readable paths, fire tails stay continuous, and impacts kick up sparks and small bursts on the target line."
        },
        {
          id: "nin_sharingan",
          name: "Sharingan (Eye Precognition)",
          cn: "万花筒写轮眼",
          tag: "瞳术·预判复制",
          preview: "fight_nin_sharingan.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Sharingan] Close-up on <Subject 1>'s eye: the iris spins into a red kaleidoscope Sharingan, tomoe rotating crisply; the gaze tracks the incoming attack with split-second precognition, pupils narrowing as the trajectory is read. Around the eye, <Subject 1>'s body loosens into a timed evasive line, anticipating <Subject 2>'s strike before it lands. Sharp eye detail, subtle blood-tear streak, tense micro-expression, motion blur on the incoming limb only."
        },
        {
          id: "nin_amaterasu",
          name: "Amaterasu Black Flames",
          cn: "天照",
          tag: "瞳术·黑炎",
          preview: "fight_nin_amaterasu.png",
          trigger: "prfight1, prfin1",
          prompt: "[Ninja Art - Amaterasu] From <Subject 1>'s gaze, inky jet-black flames ignite at the focal point of <Subject 2>'s position; the black fire clings and spreads slowly, smoke and dark embers rising, edges licking outward with an unnerving cold glow. <Subject 2> recoils from the clinging black blaze, the burn persisting on the struck surface. Distinctive black flame color, heavy smoke volume, sustained burning continuity."
        },
        {
          id: "nin_gate_door",
          name: "Gate of Life (Chakra Release)",
          cn: "杜门·开门",
          tag: "八门遁甲·查克拉爆发",
          preview: "fight_nin_gate_door.png",
          trigger: "prfight1, prfin1",
          prompt: "[Ninja Art - Gate of Life] Green chakra erupts off <Subject 1>'s body in a blazing aura, hair and clothing lifted by the surging energy; muscles tense and veins stand out as power floods the body. <Subject 1> bursts forward and drives a heavy straight punch wrapped in green chakra toward <Subject 2>; the fist connects for an instant and recoils, while <Subject 2>'s head and torso snap backward, feet skidding on impact. Readable dash, vivid green energy rim-light, forceful knockback reaction."
        },
        {
          id: "nin_shuriken_barrage",
          name: "Shuriken Barrage",
          cn: "手里剑连发",
          tag: "暗器·远程齐射",
          preview: "fight_nin_shuriken_barrage.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Shuriken Barrage] <Subject 1> flicks one hand after another, launching a rapid stream of shuriken that fan across the frame in a dense spread of spinning steel stars; each shuriken keeps a separate visible trail as it skims toward <Subject 2>'s line. <Subject 2> weaves and twists off the incoming paths, steel glancing off armor or ground with sparks. Fast release rhythm, readable individual projectiles, air-slip motion on misses."
        },
        {
          id: "nin_kunai_lunge",
          name: "Kunai Lunge Throw",
          cn: "苦无突进投掷",
          tag: "暗器·近身投掷",
          preview: "fight_nin_kunai_lunge.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Kunai Lunge] <Subject 1> closes the distance in a low forward lunge and releases a single kunai overhand at close range; the knife rotates once through the air along a clear straight line toward <Subject 2>. The throw follows a committed hip twist, sleeve and cord snapping with the motion; <Subject 2> jerks aside and the kunai buries into the surface behind with a solid thud. Coiled body mechanics, one readable projectile, clear miss-and-stick reaction."
        },
        {
          id: "nin_explosive_tag",
          name: "Explosive Tag Detonation",
          cn: "起爆符爆破",
          tag: "忍具·范围爆破",
          preview: "fight_nin_explosive_tag.png",
          trigger: "prfight1, prfin1",
          prompt: "[Ninja Art - Explosive Tag] <Subject 1> launches a tagged kunai or paper talisman that sticks to the ground/armor near <Subject 2>; a beat later a burst of orange flame and white smoke erupts outward in a radial blast, shockwave shoving dust and small stones across the ground. <Subject 2> is lifted and thrown off balance by the concussion, shielding through the blast. Delayed fuse beat, radial explosion geometry, smoke-and-debris clearance after the fireball."
        },
        {
          id: "nin_shadow_clones",
          name: "Shadow Clone Encirclement",
          cn: "影分身合围",
          tag: "分身·群战突袭",
          preview: "fight_nin_shadow_clones.png",
          trigger: "prfight1",
          prompt: "[Ninja Art - Shadow Clone Encirclement] <Subject 1> splits into several identical clones that materialize in staggered positions around <Subject 2>, closing inward from multiple sides in coordinated sync; each clone keeps the same outfit and stance, feinting and pressing the circle tighter. <Subject 2> rotates to track the surrounding threats, guard shifting between directions. Clones enter with a small smoke poof, synchronized movement, readable spacing so no two faces overlap."
        },
        {
          id: "nin_chakra_heavy_combo",
          name: "Chakra-Aura Heavy Combo",
          cn: "查克拉护体重拳连击",
          tag: "体术·觉醒连击",
          preview: "fight_nin_chakra_heavy_combo.png",
          trigger: "prfight1, prfin1",
          prompt: "[Ninja Art - Chakra Combo] Wreathed in surging chakra aura, <Subject 1> strings together a rapid close-quarters combination: a probing straight punch, a rotating hook, and a rising uppercut, each strike carrying a short energy flare on contact; blows connect momentarily and withdraw, and <Subject 2> absorbs each hit with an escalating stagger, guard folding backward. Fast but readable punch paths, energy flares synced to impact, cumulative knockback reaction."
        }
      ]
    },
    {
      id: "strikes",
      name: "Strikes (Fists & Kicks)",
      name_en: "徒手拳腿招式",
      icon: "👊",
      templates: [
        {
          id: "st_guard",
          name: "Guard Stance Standoff",
          cn: "抱架对峙",
          tag: "站姿·起手",
          preview: "fight_st_guard.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Guard Stance] <Subject 1> and <Subject 2> face off at fighting distance, both raised into tight guards: fists up near the chin, elbows tucked, weight balanced on the balls of the feet, shoulders loose and circling slightly. Footwork shifts in small arcs, eyes locked on the opponent's center; breathing controlled, muscles coiled for the opening. Stable readable stance, tiny evasive footwork, tense pre-strike stillness."
        },
        {
          id: "st_jab",
          name: "Lead Jab",
          cn: "前手直拳",
          tag: "拳法·刺拳",
          preview: "fight_st_jab.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Jab] <Subject 1> steps into range and snaps a fast lead-hand straight punch toward <Subject 2>'s face; the fist extends fully on a horizontal line, touches only for an instant, and recoils immediately. <Subject 2>'s head turns first, then the shoulders follow as the body sways off the line. Clear straight trajectory, momentary contact, immediate separation after the blow."
        },
        {
          id: "st_hook",
          name: "Rear Hook Punch",
          cn: "后手摆拳",
          tag: "拳法·摆拳",
          preview: "fight_st_hook.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Hook] <Subject 1> turns the hip and shoulder and whips a compact rear-hand hook in a horizontal arc across <Subject 2>'s jaw; the glove travels past the side of the face and clears immediately after contact. <Subject 2>'s jaw turns first, head follows, then shoulders and hips rotate away, feet sliding to absorb the hit. Rotational body mechanics, wide readable arc, independent head-and-torso reaction."
        },
        {
          id: "st_uppercut",
          name: "Rising Uppercut",
          cn: "上勾拳",
          tag: "拳法·上勾",
          preview: "fight_st_uppercut.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Uppercut] <Subject 1> drops the level and drives a vertical rising uppercut under <Subject 2>'s chin, knee bending and torso coiling before exploding upward; the fist passes through the impact line and retracts immediately. <Subject 2>'s head lifts, shoulders scraping upward, legs staggering from the upward force. Low coiled start, vertical punch path, head-lift reaction."
        },
        {
          id: "st_elbow",
          name: "Horizontal Elbow Strike",
          cn: "横肘击",
          tag: "肘法·横击",
          preview: "fight_st_elbow.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Elbow Strike] Inside the clinch distance, <Subject 1> rotates the hips and swings a tight horizontal elbow across <Subject 2>'s cheek; the elbow continues past the contact line as the torso turns, then pulls back. <Subject 2>'s head jerks sideways and the upper back buckles under the strike. Short close-range arc, bone-and-muscle leverage, immediate retraction after contact."
        },
        {
          id: "st_palm",
          name: "Palm Push Strike",
          cn: "推掌",
          tag: "掌法·推击",
          preview: "fight_st_palm.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Palm Strike] <Subject 1> opens the hand and drives an open-palm push forward into <Subject 2>'s chest/shoulder, arm extending with a sharp hip thrust behind it; the palm plants for a beat then releases. <Subject 2>'s upper body rocks backward, heels dragging as the shove creates space between the two. Flat hand geometry, pushing force along the arm, backward stagger reaction."
        },
        {
          id: "st_knee",
          name: "Rising Knee Strike",
          cn: "顶膝",
          tag: "膝法·顶击",
          preview: "fight_st_knee.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Knee Strike] <Subject 1> closes the distance, anchors the support foot, and drives a sharp upward knee into <Subject 2>'s abdomen/ribs; the thigh lifts with a snap then lowers immediately. <Subject 2>'s body folds forward independently, torso compressing toward the struck side, elbows dropping. Straight upward knee path, clinch-range balance, body-fold reaction."
        },
        {
          id: "st_flying_kick",
          name: "Flying Jump Kick",
          cn: "腾空飞踢",
          tag: "腿法·腾空",
          preview: "fight_st_flying_kick.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Move - Flying Kick] <Subject 1> launches off the ground in a forward jump, legs extended toward <Subject 2> in a flying kick; the body travels across the frame with trailing leg and arms balancing the leap. The foot connects for an instant then <Subject 1> retracts and lands in a recovery stance; <Subject 2> is knocked back off balance. Readable airborne arc, extended kicking line, landing recovery and knockback reaction."
        },
        {
          id: "st_roundhouse",
          name: "Roundhouse Kick",
          cn: "回旋踢",
          tag: "腿法·横扫",
          preview: "fight_st_roundhouse.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Roundhouse] <Subject 1> pivots on the support foot and whips a horizontal roundhouse kick through the air in a wide arc toward <Subject 2>'s head/ribs; the leg sweeps past the contact line and the body resets into guard. <Subject 2> ducks or tilts away, the kick either grazing past or thudding against the raised forearm. Rotational hip turn, wide leg arc, last-instant deflection or hit reaction."
        },
        {
          id: "st_low_sweep",
          name: "Low Sweep Kick",
          cn: "低位扫腿",
          tag: "腿法·扫堂",
          preview: "fight_st_low_sweep.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Low Sweep] <Subject 1> drops low and sweeps a leg horizontally across <Subject 2>'s lead ankle/leg in a fast foot-level kick; the leg brushes through the support leg then withdraws. <Subject 2> hops or stumbles off balance, arms windmilling to recover. Crouched low posture, ground-level leg path, balance-break reaction."
        },
        {
          id: "st_back_lean",
          name: "Back Lean Dodge",
          cn: "后仰闪避",
          tag: "闪避·后仰",
          preview: "fight_st_back_lean.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Back Lean Dodge] As <Subject 2>'s strike rushes past, <Subject 1> leans the torso sharply backward from the waist, chin tucking and arms shifting to keep balance; the incoming fist/leg slides through the air in front of the chest without contact. <Subject 1> then springs back upright into guard. Deep backward angle, near-miss air trail, smooth return to stance."
        },
        {
          id: "st_side_slip",
          name: "Crouch Side Slip",
          cn: "沉身侧闪",
          tag: "闪避·侧闪",
          preview: "fight_st_side_slip.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Side Slip] <Subject 1> bends the knees and slips the torso off-line to one side, letting <Subject 2>'s straight punch pass over the shoulder; weight rides low on the bent legs, head and shoulders moving together around the attack. After the punch clears, <Subject 1> rises back to fighting stance. Low coiled evasion, lateral head movement, no contact on the missed strike."
        }
      ]
    },
    {
      id: "grapple",
      name: "Grapple & Takedown",
      name_en: "摔投缠斗",
      icon: "🤼",
      templates: [
        {
          id: "gr_clinch",
          name: "Close Clinch",
          cn: "近身缠抱",
          tag: "缠斗·搂抱",
          preview: "fight_gr_clinch.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Clinch] <Subject 1> rushes inside and wraps both arms around <Subject 2>'s upper body/shoulders in a tight standing clinch; chest-to-chest, heads tight, legs driving for position. Both strain against each other, feet shuffling in small steps, muscle tension visible as each tries to control the tie-up. Tight body contact, leveraged arm position, gritty exertion balance."
        },
        {
          id: "gr_parry",
          name: "Arm Parry Block",
          cn: "架臂格挡",
          tag: "防御·架臂",
          preview: "fight_gr_parry.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Parry Block] <Subject 1> raises the forearm and absorbs <Subject 2>'s strike with a hard parry; forearm meets the incoming limb at an angle, deflecting the blow off to the side rather than taking it square. The arm braces under the impact, shoulder absorbing the jolt, then resets to guard. Clean blocking angle, deflection trajectory, brace-and-recover reaction."
        },
        {
          id: "gr_throat_clamp",
          name: "Throat Clamp",
          cn: "锁喉钳制",
          tag: "缠斗·钳制",
          preview: "fight_gr_throat_clamp.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Move - Throat Clamp] <Subject 1> gets behind <Subject 2> and locks a forearm across the throat/neck, other hand clasping over the wrist to cinch the clamp; the body leans back to add leverage. <Subject 2> grabs at the choking arm, steps and twists trying to peel free, balance compromised. Rear-body control, tight forearm across the neck, struggling escape reaction."
        },
        {
          id: "gr_leg_takedown",
          name: "Leg Hook Takedown",
          cn: "抱腿绊摔",
          tag: "摔投·绊摔",
          preview: "fight_gr_leg_takedown.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Move - Leg Takedown] <Subject 1> drives low, wraps both arms around <Subject 2>'s lead leg, and lifts/tilts while hooking the supporting leg; <Subject 2>'s base collapses and the body falls heavily sideways to the ground. <Subject 1> stays attached through the takedown, landing in a controlling position. Low entry dive, leg-hook leverage, guided fall and ground impact."
        },
        {
          id: "gr_ground_mount",
          name: "Ground Mount Control",
          cn: "地面压制",
          tag: "地面·上位压制",
          preview: "fight_gr_ground_mount.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Move - Ground Mount] <Subject 1> settles into mount on top of <Subject 2> on the ground, knees planted on either side of the ribs, weight pinned forward; <Subject 2> lies on the back, arms raising to block and bucking the hips to escape. <Subject 1> holds the base steady, posture compact over the pinned opponent. Top-and-bottom body geometry, ground friction, escape-and-control struggle."
        },
        {
          id: "gr_close_grapple",
          name: "Close-Quarters Grapple",
          cn: "擒拿缠斗",
          tag: "缠斗·擒拿",
          preview: "fight_gr_close_grapple.png",
          trigger: "prfight1",
          prompt: "[Fight Move - Close Grapple] The two fighters tangle at arm's length, wrists and forearms tying up in mutual grips; each tries to control the other's elbow and shoulder, stepping around for angle and position. Arms strain, shoulders rotate, feet circle on the ground; neither secures a clean throw. Tight grip exchanges, circling footwork, balanced stalemate pressure."
        }
      ]
    },
    {
      id: "weapon",
      name: "Weapons & Swordplay",
      name_en: "兵器剑术招式",
      icon: "⚔️",
      templates: [
        {
          id: "wp_iaido_thrust",
          name: "Iaido Thrust",
          cn: "居合突刺",
          tag: "剑术·突刺",
          preview: "fight_wp_iaido_thrust.png",
          trigger: "prfight1",
          prompt: "[Weapon Move - Iaido Thrust] <Subject 1> draws and launches a single straight sword thrust in one fluid motion; the blade extends along a centerline directly toward <Subject 2>'s chest, hilt and body driving forward together. The point threatens for an instant then <Subject 1> resets the blade; <Subject 2> twists off the line. Sharp centerline thrust, one fast draw-and-stab, sidestep miss reaction."
        },
        {
          id: "wp_horizontal_slash",
          name: "Horizontal Sword Slash",
          cn: "横剑劈斩",
          tag: "剑术·横斩",
          preview: "fight_wp_horizontal_slash.png",
          trigger: "prfight1",
          prompt: "[Weapon Move - Horizontal Slash] <Subject 1> swings the blade in a wide horizontal arc from one side to the other, shoulders and hips rotating through the cut; steel whistles through the air along a sweeping line toward <Subject 2>. <Subject 2> leans back or drops under the arc, the blade passing overhead/by the torso with a light trail. Full rotational slash, wide readable arc, near-miss reaction."
        },
        {
          id: "wp_sword_qi_breach",
          name: "Golden Sword Qi Breach",
          cn: "金色剑气破甲",
          tag: "剑术·剑气破防",
          preview: "fight_wp_sword_qi_breach.png",
          trigger: "prfight1, prfin1",
          prompt: "[Weapon Move - Sword Qi Breach] <Subject 1> channels golden light along the blade and releases a crescent of glowing gold sword-qi that cuts forward through the air; the radiant arc shatters stone/armor on its path, fragments and sparks spraying outward. <Subject 2> raises a guard as the golden wave crashes across the defense, debris scattering. Luminous energy edge, solid impact cracking armor/stone, golden particle burst."
        },
        {
          id: "wp_sword_barrage",
          name: "Orbiting Sword Barrage",
          cn: "万剑归宗",
          tag: "剑术·环绕剑雨",
          preview: "fight_wp_sword_barrage.png",
          trigger: "prfight1, prfin1",
          prompt: "[Weapon Move - Sword Barrage] Dozens of blades rise and orbit around <Subject 1> in a rotating ring, then launch inward/forward in a converging sword rain; each blade holds a visible trajectory as it streaks toward <Subject 2>'s position. <Subject 2> deflects or weaves between the flying steel, weapons piercing the ground/armor around the line. Orbital assembly, converging projectiles, impact sparks and planted blades."
        },
        {
          id: "wp_crescent_wave",
          name: "Crescent Moon Sword Wave",
          cn: "月牙剑气",
          tag: "剑术·远程气刃",
          preview: "fight_wp_crescent_wave.png",
          trigger: "prfight1",
          prompt: "[Weapon Move - Crescent Wave] <Subject 1> sweeps the blade downward and releases a translucent crescent-shaped energy wave that glides across the ground toward <Subject 2>; the moon-shaped blade of light skims forward with a trailing edge of cold glow. <Subject 2> leaps aside as the crescent passes, carving a faint trench in the surface behind. Clean moon silhouette, low traveling wave, dodge and ground-feedback reaction."
        },
        {
          id: "wp_spear_volley",
          name: "Spear Charge Volley",
          cn: "长矛突阵",
          tag: "兵器·军阵突刺",
          preview: "fight_wp_spear_volley.png",
          trigger: "prfight1",
          prompt: "[Weapon Move - Spear Volley] Rank after rank of spearmen drive their long spears forward in coordinated level thrusts toward the front line; shafts extend in unison, points surging as a wall of steel. The charging wave presses forward, dust kicked up by advancing footwork. Unified spear lines, synchronized thrust rhythm, mass forward pressure."
        },
        {
          id: "wp_staff_clash",
          name: "Staff / Weapon Clash",
          cn: "法杖对撞",
          tag: "兵器·硬撼",
          preview: "fight_wp_staff_clash.png",
          trigger: "prfight1",
          prompt: "[Weapon Move - Staff Clash] <Subject 1> and <Subject 2> cross their staffs/blades in a direct clash; weapons lock at the center, both pushing hard against the leveraged lock, sparks flying from the contact point. Feet brace and slide on the ground, muscles straining as they wrestle for position. Central weapon lock, mutual pushing force, spark and brace feedback."
        }
      ]
    },
    {
      id: "spell",
      name: "Spell & Energy Duel",
      name_en: "法术能量斗法",
      icon: "✨",
      templates: [
        {
          id: "sp_energy_bolt",
          name: "Energy Bolt Blast",
          cn: "能量弹轰击",
          tag: "法术·远程轰击",
          preview: "fight_sp_energy_bolt.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Energy Bolt] <Subject 1> gathers a glowing sphere of energy in the palm and launches a fast glowing bolt straight at <Subject 2>; the projectile streaks forward with a compact light trail. On impact the energy detonates in a burst of light and shockwave, <Subject 2> knocked sideways by the blast. Concentrated charge, straight projectile path, radiant burst and knockback."
        },
        {
          id: "sp_purple_lightning",
          name: "Purple Lightning Strike",
          cn: "紫电冲击",
          tag: "法术·雷电",
          preview: "fight_sp_purple_lightning.png",
          trigger: "prfight1, prfin1",
          prompt: "[Spell Move - Purple Lightning] Crackling violet lightning arcs from <Subject 1>'s outstretched hand and lunges toward <Subject 2> in branching electric tendrils; purple sparks crawl across the struck surface, light strobing around the body. <Subject 2> arches under the jolt, muscles convulsing against the discharge. Jagged electric branches, purple illumination, spasming hit reaction."
        },
        {
          id: "sp_fire_dragon",
          name: "Fire Dragon Breath",
          cn: "火龙吐息",
          tag: "法术·火焰龙形",
          preview: "fight_sp_fire_dragon.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Fire Dragon Breath] A roaring fire-dragon head forms from swirling flames and surges forward, jaws open, trailing a body of coiling fire; the dragon-shaped flame bears down on <Subject 2>, heat haze and embers rolling ahead. <Subject 2> blocks or evades as the flame form crashes and scatters into a fireball. Dragon-shaped flame silhouette, continuous fire body, ember scatter on impact."
        },
        {
          id: "sp_ice_blade",
          name: "Ice Blade Clash",
          cn: "冰刃对决",
          tag: "法术·冰系兵刃",
          preview: "fight_sp_ice_blade.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Ice Blade] <Subject 1> manifests a blade of condensed ice and drives a freezing slash toward <Subject 2>; frost crystal ridges run along the edge, cold mist peeling off the weapon. The ice slash cracks and scatters frost shards on deflection; <Subject 2> parries with a matching counter-blade, ice splinters spraying between them. Crystalline ice texture, cold vapor, shatter-and-spray feedback."
        },
        {
          id: "sp_ice_dragon",
          name: "Coiling Ice Dragon",
          cn: "冰龙盘旋",
          tag: "法术·冰系龙形",
          preview: "fight_sp_ice_dragon.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Ice Dragon] A serpentine dragon formed of frozen scales and frost coils up around the battlefield, body winding in a spiral, ice crystals and cold mist drifting from its coils; the ice dragon arcs toward <Subject 2> with sweeping frozen wings. <Subject 2> skates back on the slick icy surface under the dragon's approach. Long coiling body, translucent ice scales, slippery ground feedback."
        },
        {
          id: "sp_water_burst",
          name: "Water Shockwave Burst",
          cn: "水浪爆裂冲击",
          tag: "法术·水系冲击",
          preview: "fight_sp_water_burst.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Water Burst] A wall of churning water surges outward in a broad wave from <Subject 1>'s casting line, spray and white foam bursting off the crest; the liquid crash rolls toward <Subject 2> and slams into the defense, water exploding sideways into a wide spray. Heavy wave volume, foam and airborne droplets, lateral splash clearance."
        },
        {
          id: "sp_dharma_apparition",
          name: "Multi-Arm Dharma Apparition",
          cn: "法相多臂虚影",
          tag: "法术·法相虚影",
          preview: "fight_sp_dharma_apparition.png",
          trigger: "prfight1, prfin1",
          prompt: "[Spell Move - Dharma Apparition] A giant translucent multi-arm dharma phantom rises behind/above <Subject 1>, several ethereal arms raised in synchronized mudras and weapon poses; the apparition looms over the fight with a radiant halo. <Subject 1> channels through the phantom, and the ghostly arms mirror the downward pressure of the assault. Giant spectral silhouette, stacked arms, translucent overlay with rim light."
        },
        {
          id: "sp_ring_aura_slash",
          name: "Ringing Aura Ring Slash",
          cn: "环形护体光斩",
          tag: "法术·范围光环",
          preview: "fight_sp_ring_aura_slash.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Ring Aura Slash] A circular ring of light flares outward around <Subject 1> and expands across the ground in a widening halo blade; the luminous circle sweeps past the surroundings, cutting a clean ring through debris and mist. <Subject 2> leaps clear as the ring passes beneath the position. Expanding circle geometry, radial light trail, ground ring feedback."
        },
        {
          id: "sp_golden_dragon_armor",
          name: "Golden Dragon Armor",
          cn: "金龙护体",
          tag: "法术·护体幻化",
          preview: "fight_sp_golden_dragon_armor.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Golden Dragon Armor] A coiling golden dragon of light wraps around <Subject 1>'s body, scales and clawed limbs forming a protective armor shell of shimmering gold; the dragon head rests over the shoulder, golden aura pouring off the silhouette. <Subject 1> stands fortified inside the radiant defense as attacks glance off the golden shell. Entwining dragon form, gilded scale overlay, deflecting-impact glow."
        },
        {
          id: "sp_flame_spiral",
          name: "Flame Spiral Dash",
          cn: "火焰螺旋推进",
          tag: "法术·火焰突进",
          preview: "fight_sp_flame_spiral.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Flame Spiral Dash] <Subject 1> erupts forward inside a twisting spiral of fire, the body cutting through a rotating column of orange-red flame; a tail of swirling embers follows the dash line as the caster closes on <Subject 2>. The spiraling fire pressure slams into the guard, heat distortion and sparks wrapping the impact. Rotating flame column, forward dash momentum, ember tail and heat haze."
        },
        {
          id: "sp_spinning_flame_slash",
          name: "Spinning Flame Slash",
          cn: "火焰旋斩",
          tag: "法术·火焰斩击",
          preview: "fight_sp_spinning_flame_slash.png",
          trigger: "prfight1",
          prompt: "[Spell Move - Spinning Flame Slash] <Subject 1> spins the body and releases a circular arc of flame that whirls outward in a spinning fire blade; the burning ring sweeps around the cast, trailing fire ribbon as it rotates toward <Subject 2>. The flaming slash skims past and scatters embers across the ground. Circular rotating fire arc, spinning body momentum, ember scatter on miss."
        }
      ]
    },
    {
      id: "battlefield",
      name: "Battlefield & Group Combat",
      name_en: "群战战场招式",
      icon: "🏯",
      templates: [
        {
          id: "bf_army_charge",
          name: "Army Charge",
          cn: "军阵冲锋",
          tag: "群战·冲锋",
          preview: "fight_bf_army_charge.png",
          trigger: "prfight1",
          prompt: "[Battlefield - Army Charge] Massed ranks of fighters surge forward together across the open ground, banners and weapons lifting as the line advances in a coordinated charge; dust rolls up under the rushing feet, individual figures merging into a pressing front. The wave of bodies closes distance on the opposing formation. Unified forward momentum, rank-and-file spacing, dust and ground churn."
        },
        {
          id: "bf_aerial_leap",
          name: "Aerial Leap (Lightness Skill)",
          cn: "轻功飞跃",
          tag: "身法·腾空飞跃",
          preview: "fight_bf_aerial_leap.png",
          trigger: "prfight1",
          prompt: "[Battlefield - Aerial Leap] <Subject 1> launches into a long airborne leap, body arcing high over the battlefield between broken ground and debris; robes and hair trail in the wind, limbs extending through the float. The descent carries toward the next landing point with a controlled crouch on touch-down. High readable trajectory, wind-blown clothing, landing absorption crouch."
        },
        {
          id: "bf_ground_rift",
          name: "Ground Rift Shockwave",
          cn: "裂地冲击",
          tag: "群战·地面冲击",
          preview: "fight_bf_ground_rift.png",
          trigger: "prfight1, prfin1",
          prompt: "[Battlefield - Ground Rift] A shockwave ripples outward along the ground and splits a jagged rift through the stone/earth in a straight line, cracked slabs lifting and debris tumbling into the fissure; red-hot energy glows along the break. The force sends nearby figures staggering sideways along the crack line. Radial ground fracture, lifting slabs, shockwave knockback on nearby fighters."
        },
        {
          id: "bf_red_ribbon_dash",
          name: "Red Ribbon Dash",
          cn: "红绫突进",
          tag: "身法·红带突进",
          preview: "fight_bf_red_ribbon_dash.png",
          trigger: "prfight1",
          prompt: "[Battlefield - Ribbon Dash] <Subject 1> streaks forward with a long red ribbon/sash trailing behind in a flowing red arc; the ribbon whips through the air following the fast dash, the body cutting low across the frame toward the target line. Speed lines and kicked-up dust mark the dash path. Flowing ribbon geometry, fast forward motion, trailing cloth and dust."
        },
        {
          id: "bf_wall_of_fire",
          name: "Advancing Wall of Fire",
          cn: "火墙推进",
          tag: "群战·火墙",
          preview: "fight_bf_wall_of_fire.png",
          trigger: "prfight1",
          prompt: "[Battlefield - Wall of Fire] A continuous wall of flame rolls forward across the field, an even crest of fire advancing ahead of the fighters; smoke and embers lift above the blaze, heated air warping the line ahead. The fire front presses the retreating line backward across the scorched ground. Even advancing fire line, sustained blaze, smoke-and-ember column."
        },
        {
          id: "bf_roll_recovery",
          name: "Roll Recovery",
          cn: "翻滚起身",
          tag: "身法·受身翻滚",
          preview: "fight_bf_roll_recovery.png",
          trigger: "prfight1",
          prompt: "[Battlefield - Roll Recovery] After being knocked down, <Subject 1> tucks the chin and rolls sideways across the ground in a controlled tumble, shoulder and back absorbing the roll, then springs upright back into a guarded stance. Clothing and dust trail the rotation, feet settling firmly on recovery. Tucked roll mechanics, ground contact, quick return to stance."
        }
      ]
    },
    {
      id: "fight_camera",
      name: "Fight Camera & Cutting",
      name_en: "打斗专用运镜",
      icon: "🎥",
      templates: [
        {
          id: "cam_impact_frame",
          name: "Impact Freeze Frame",
          cn: "冲击帧",
          tag: "镜头·冲击定格",
          preview: "fight_cam_impact_frame.png",
          trigger: "prfight1",
          prompt: "[Fight Camera - Impact Frame] On the moment of impact, the frame holds a hard freeze for a beat: struck limb, flying debris and facial expression locked mid-motion, subtle hit-stop shake radiating from the contact point, sharp detail on the strike before motion resumes. Freeze beat centered on the blow, radial impact emphasis, controlled camera micro-shake."
        },
        {
          id: "cam_kill_strike",
          name: "Kill-Strike Highlight",
          cn: "斩杀瞬间特效",
          tag: "镜头·终结特写",
          preview: "fight_cam_kill_strike.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Camera - Kill-Strike] The decisive blow is framed as a tight highlight: close angle on the finishing strike, slow emphasis on the contact, a burst of light/shockwave at the hit point, then the opponent's collapse reaction held in frame. Lens pushes slightly into the impact, highlight glow on the weapon/fist, clear cause-and-effect knockdown."
        },
        {
          id: "cam_artistic",
          name: "Artistic Frame",
          cn: "艺术镜头",
          tag: "镜头·写意构图",
          preview: "fight_cam_artistic.png",
          trigger: "prfight1",
          prompt: "[Fight Camera - Artistic Frame] The fight is staged as an artistic composition: strong silhouette against backlight, negative space around the fighters, deliberate pose held between exchanges, atmospheric mist and rim light carving the figures. Camera rests on the composed tableau before the next exchange. Painterly framing, backlit silhouette, moody atmosphere over action clarity."
        },
        {
          id: "cam_handheld_follow",
          name: "Handheld Fight Tracking",
          cn: "打斗跟拍运镜",
          tag: "镜头·手持跟拍",
          preview: "fight_cam_handheld_follow.png",
          trigger: "prfight1",
          prompt: "[Fight Camera - Handheld Tracking] The camera follows the exchange with natural handheld shake, sidestepping and pushing in alongside the fighters to keep the action centered; quick reframing as bodies move, slight lens sway matching the pace, documentary realism on the fight line. Handheld micro-shake, lateral tracking, subject kept in frame through movement."
        },
        {
          id: "cam_three_hit",
          name: "Three-Hit Montage",
          cn: "命中三连镜",
          tag: "镜头·连击剪辑",
          preview: "fight_cam_three_hit.png",
          trigger: "prfight1, prfin1",
          prompt: "[Fight Camera - Three-Hit Montage] The combination is told in three quick matched cuts: first blow from a wide side angle, second from a tighter front angle, third from a low close-up on the impact; each cut lands on a separate strike, reaction carried across the cut between angles. Three distinct framings, cut-on-impact rhythm, continuous hit reaction across shots."
        },
        {
          id: "cam_slowmo_ramp",
          name: "Slow-Mo Speed Ramp",
          cn: "慢动作与变速",
          tag: "镜头·变速",
          preview: "fight_cam_slowmo_ramp.png",
          trigger: "prfight1, prfin1, prslow1",
          prompt: "[Fight Camera - Speed Ramp] The strike builds at normal speed, then on the hitting instant drops into brief slow motion: extended contact, trailing debris and sweat/ember particles hanging in the air, before snapping back to real-time pace for the recovery. Explicit ramp down on impact and ramp up after; slow-mo only on the finishing beat."
        },
        {
          id: "cam_beat_sync",
          name: "Beat-Synced Cut",
          cn: "声画卡点",
          tag: "镜头·节拍卡点",
          preview: "fight_cam_beat_sync.png",
          trigger: "prfight1",
          prompt: "[Fight Camera - Beat Sync] Cuts and strike hits land exactly on the beat/impact pulse: each blow, dodge and flash aligns to a sharp audio hit, motion snapping into place on each cue. Movement cadence matches the rhythmic punches, no stray action drifting off the beat. Cut-on-beat alignment, strike timing synced to pulse, tight rhythmic pacing."
        }
      ]
    },
    {
      id: "fx_hit",
      name: "Hit Feedback & Destruction",
      name_en: "命中反馈与环境破坏",
      icon: "💥",
      templates: [
        {
          id: "fx_hit_feedback",
          name: "Hit Impact Feedback",
          cn: "命中冲击反馈",
          tag: "特效·命中反馈",
          preview: "fight_fx_hit_feedback.png",
          trigger: "prfight1",
          prompt: "[FX - Hit Feedback] Each landed strike carries a distinct impact readout: a short flash at the contact point, a compressed shockwave ripple, and a matched body reaction on the struck fighter; the flare lasts only the instant of contact then clears. Punch/limb stays readable above the effect, no flash obscuring the face or hands."
        },
        {
          id: "fx_debris",
          name: "Debris Spray",
          cn: "碎屑飞溅",
          tag: "特效·碎屑",
          preview: "fight_fx_debris.png",
          trigger: "prfight1",
          prompt: "[FX - Debris Spray] On heavy impact, stones, splinters and dust particles burst outward in a radial spray, fragments arcing through the air and settling around the strike point; kicked-up debris follows the force direction rather than floating uniformly. Particle size variation, outward scatter, gravity settle after the burst."
        },
        {
          id: "fx_ground_crack",
          name: "Ground Cracking",
          cn: "地面崩裂",
          tag: "特效·环境破坏",
          preview: "fight_fx_ground_crack.png",
          trigger: "prfight1, prfin1",
          prompt: "[FX - Ground Cracking] A hard landing or slam cracks the ground beneath: jagged fissures spiderweb outward from the point of impact, thin slabs lifting at the edges, dust leaking from the breaks. The damage spreads from the contact center outward, scaling with the force of the blow. Radial crack pattern, lifted slab edges, dust seepage from fractures."
        },
        {
          id: "fx_continuity",
          name: "FX Continuity",
          cn: "特效连续衔接",
          tag: "特效·连续性",
          preview: "fight_fx_continuity.png",
          trigger: "prfight1",
          prompt: "[FX - Continuity] Energy trails, fire ribbons and aura effects keep consistent form and color across the whole clip: the same flame hue, particle behavior and light direction persist from cast through travel to impact, no shape or color jump between beats. Effects connect physically to the caster/weapon and persist until they dissipate."
        }
      ]
    }
  ]
};

// 若已加载电影工厂内置模板库，自动合并分类（可选接线，不影响独立使用）
if (typeof window.H3_FILM_TEMPLATES !== "undefined" && window.H3_FILM_TEMPLATES) {
  window.H3_FIGHT_TEMPLATES.categories.forEach((cat) => {
    if (!window.H3_FILM_TEMPLATES.categories.some((c) => c.id === cat.id)) {
      window.H3_FILM_TEMPLATES.categories.push(cat);
    }
  });
}
