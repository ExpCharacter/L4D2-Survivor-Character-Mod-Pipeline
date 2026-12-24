$modelname "survivors/survivor_teenangst_light.mdl"

$DiscardVertexAnimationNormals

$model "face" "../shared/bp_face.smd" {
    mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0
    flexfile "../shared/bp_face.vta"
    {
        defaultflex frame 0
        flex "upper_left_lowerer" frame 1
        flex "upper_right_lowerer" frame 2
        flex "mouth_open" frame 3
        flex "mouth_wide" frame 4
        flex "mouth_round" frame 5
        flex "mouth_closed" frame 6
        flex "smile" frame 7
        flex "frown" frame 8
        flex "eyes_up" frame 9
        flex "eyes_down" frame 10
        flex "brow_up_l" frame 11
        flex "brow_up_r" frame 12
        flex "brow_down_l" frame 13
        flex "brow_down_r" frame 14
        flex "concern" frame 15
        flex "wide_eyes" frame 16
        flex "lip_tight" frame 17
        flex "phoneme_oo" frame 18
        flex "phoneme_ee" frame 19
        flex "mouth_sad" frame 20
        flex "eyes_left" frame 21
        flex "eyes_right" frame 22
    }

    flexcontroller eyelid range 0 1 "right_lid_raiser"
    flexcontroller eyelid range 0 1 "left_lid_raiser"
    flexcontroller eyelid range 0 1 "right_lid_tightener"
    flexcontroller eyelid range 0 1 "left_lid_tightener"
    flexcontroller eyelid range 0 1 "right_lid_droop"
    flexcontroller eyelid range 0 1 "left_lid_droop"
    flexcontroller eyelid range 0 1 "right_lid_closer"
    flexcontroller eyelid range 0 1 "left_lid_closer"
    flexcontroller eyelid range 0 1 "half_closed"
    flexcontroller eyelid range 0 1 "blink"
    flexcontroller eyelid range 0 1 "right_lid_squinter"
    flexcontroller eyelid range 0 1 "left_lid_squinter"
    flexcontroller brow range 0 1 "right_inner_raiser"
    flexcontroller brow range 0 1 "left_inner_raiser"
    flexcontroller brow range 0 1 "right_outer_raiser"
    flexcontroller brow range 0 1 "left_outer_raiser"
    flexcontroller brow range 0 1 "right_lowerer"
    flexcontroller brow range 0 1 "left_lowerer"
    flexcontroller nose range 0 1 "right_cheek_raiser"
    flexcontroller nose range 0 1 "left_cheek_raiser"
    flexcontroller nose range 0 1 "right_wrinkler"
    flexcontroller nose range 0 1 "left_wrinkler"
    flexcontroller nose range 0 1 "dilator"
    flexcontroller mouth range 0 1 "right_upper_raiser"
    flexcontroller mouth range 0 1 "left_upper_raiser"
    flexcontroller mouth range 0 1 "right_corner_puller"
    flexcontroller mouth range 0 1 "left_corner_puller"
    flexcontroller mouth range 0 1 "right_corner_depressor"
    flexcontroller mouth range 0 1 "left_corner_depressor"
    flexcontroller mouth range 0 1 "chin_raiser"
    flexcontroller phoneme range 0 1 "right_part"
    flexcontroller phoneme range 0 1 "left_part"
    flexcontroller phoneme range 0 1 "right_puckerer"
    flexcontroller phoneme range 0 1 "left_puckerer"
    flexcontroller phoneme range 0 2 "right_funneler"
    flexcontroller phoneme range 0 2 "left_funneler"
    flexcontroller phoneme range 0 1 "right_stretcher"
    flexcontroller phoneme range 0 1 "left_stretcher"
    flexcontroller phoneme range 0 1 "bite"
    flexcontroller phoneme range 0 1 "presser"
    flexcontroller phoneme range 0 1 "tightener"
    flexcontroller phoneme range 0 1 "jaw_clencher"
    flexcontroller phoneme range 0 2 "jaw_drop"
    flexcontroller phoneme range 0 1 "right_mouth_drop"
    flexcontroller phoneme range 0 1 "left_mouth_drop"
    flexcontroller mouth range 0 1 "right_cheek_puffer"
    flexcontroller mouth range 0 1 "left_cheek_puffer"
    flexcontroller mouth range -1 1 "mouth_sideways"
    flexcontroller mouth range -1 1 "jaw_sideways"
    flexcontroller mouth range 0 1 "lower_lip"
    flexcontroller eyes range -30 30 "eyes_updown"
    flexcontroller eyes range -30 30 "eyes_rightleft"
    flexcontroller manual range 0 1 "wink_left"
    flexcontroller manual range 0 1 "wink_right"
    flexcontroller manual range 0 1 "mouth_widen"
    flexcontroller manual range 0 1 "lip_pucker"
    flexcontroller manual range 0 1 "mouth_closed"
    flexcontroller manual range 0 1 "smile"
    flexcontroller manual range 0 1 "frown"

    localvar lip_suppress
    localvar jaw_blend
    localvar jaw_eff
    localvar jaw_gate
    localvar fn_sum
    localvar fn_gate
    localvar pk_sum
    localvar pk_gate
    localvar raw_open
    localvar raw_round
    localvar raw_oo
    localvar raw_ee
    localvar raw_wide
    localvar mouth_sum
    localvar mouth_scale
    %lip_suppress = max(0,1-min(1,presser*0.90+bite*0.65))
    %jaw_blend = jaw_drop/(jaw_drop+jaw_clencher+0.0001)
    %jaw_eff = min(1.15,jaw_drop*%jaw_blend)
    %jaw_gate = min(1,%jaw_eff*2.50)
    %fn_sum = left_funneler+right_funneler
    %fn_gate = max(%jaw_gate,min(1,max(0,%fn_sum-0.90)*1.10))
    %pk_sum = left_puckerer+right_puckerer
    %pk_gate = max(%jaw_gate,min(1,max(0,%pk_sum-0.60)*1.25))
    %raw_open = min(1,%jaw_eff*(0.75+min(0.35,(left_mouth_drop+right_mouth_drop)*0.175)))*%lip_suppress
    %raw_round = min(1,max(lip_pucker,%fn_sum*0.28*%fn_gate))*%lip_suppress
    %raw_oo = min(1,%pk_sum*0.45*%pk_gate)*%lip_suppress
    %raw_ee = min(1,(left_part+right_part)*0.42*%jaw_gate)*max(0,1-min(1,%jaw_eff*0.70))*%lip_suppress
    %raw_wide = min(1,max(mouth_widen,(left_stretcher+right_stretcher)*0.42*%jaw_gate))*max(0,1-min(1,%jaw_eff*0.55))*%lip_suppress
    %mouth_sum = max(0.001,%raw_open+%raw_round*0.85+%raw_oo*0.45+%raw_ee*0.60+%raw_wide*0.35)
    %mouth_scale = min(1,1.05/%mouth_sum)
    %upper_left_lowerer = min(1,max(wink_left,left_lid_closer+blink*(1-left_lid_closer))+0.30*half_closed)
    %upper_right_lowerer = min(1,max(wink_right,right_lid_closer+blink*(1-right_lid_closer))+0.30*half_closed)
    %mouth_open = %raw_open*%mouth_scale
    %mouth_wide = %raw_wide*%mouth_scale
    %mouth_round = %raw_round*%mouth_scale
    %mouth_closed = min(1,max(mouth_closed,max(min(1,presser)*0.85,jaw_clencher*0.65)))
    %smile = min(1,max(smile,(left_corner_puller+right_corner_puller)*0.42))
    %frown = frown
    %eyes_up = max(0,-eyes_updown/30)
    %eyes_down = max(0,eyes_updown/30)
    %brow_up_l = max(left_inner_raiser,left_outer_raiser*0.75)
    %brow_up_r = max(right_inner_raiser,right_outer_raiser*0.75)
    %brow_down_l = left_lowerer*0.78
    %brow_down_r = right_lowerer*0.78
    %concern = min(left_inner_raiser,right_inner_raiser)*min(left_lowerer,right_lowerer)*0.8
    %wide_eyes = (left_lid_raiser+right_lid_raiser)*0.26*(1-blink)
    %lip_tight = min(1,max(tightener,bite*0.6)*0.55)
    %phoneme_oo = %raw_oo*%mouth_scale
    %phoneme_ee = %raw_ee*%mouth_scale
    %mouth_sad = min(1,(left_corner_depressor+right_corner_depressor)*0.48)
    %eyes_left = max(0,eyes_rightleft/30)
    %eyes_right = max(0,-eyes_rightleft/30)
    %mouth = min(1,%mouth_open+%mouth_round*0.75+%phoneme_ee*0.55+%phoneme_oo*0.45+%mouth_wide*0.30)
}

$body "body_dress" "../shared/bp_body_dress.smd"
$body "body_acc" "../shared/bp_body_acc.smd"
$body "skin_tights" "../shared/bp_skin_tights.smd"
$body "hair" "../shared/bp_hair.smd"
$body "hat" "../shared/bp_hat.smd"
$body "glass" "../shared/bp_glass.smd"

$surfaceprop "flesh"
$contents "solid"
$illumposition 0 -0.861 32.0
$eyeposition 0 0 59.40
$maxeyedeflection 30
$forcephonemecrossfade
$ambientboost
$mostlyopaque

$cdmaterials "models/survivors/alf_zoey/"

$include "../shared/attachment.qci"
$include "../shared/hbox.qci"
$include "../shared/bonemerge.qci"
$include "../shared/DefineBones.qci"

$proceduralbones "../shared/alf_correctives.vrd"

$include "../shared/jigglebone.qci"

$include "../shared/poseparameter.qci"
$include "../shared/ikchain.qci"
$include "../shared/ikautoplaylock.qci"

$include "../qc/animation_teenangst_light.qci"
