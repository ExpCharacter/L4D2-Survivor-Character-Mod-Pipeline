$modelname "weapons/arms/v_arms_producer_new.mdl"
$model "arms" "../shared/luotianyi_arms.smd"
$surfaceprop "flesh"
$contents "solid"
$mostlyopaque
$cdmaterials "models/weapons/arms/luotianyi_starry_rochelle/"

$include "../shared/arms_bonemerge_louis59.qci"

// 4 根左右手腕双条垂丝带双节锁长物理飘动骨（严格不写 allow_length_flex -> flags == 0x0031）
$jigglebone "lty_1p_wrib_l_0"
{
	is_flexible
	{
		length 2.845
		tip_mass 1.80
		pitch_stiffness 120.0
		pitch_damping 12.0
		yaw_stiffness 120.0
		yaw_damping 12.0
		along_stiffness 100
		along_damping 0
		angle_constraint 24.0
	}
}

$jigglebone "lty_1p_wrib_l_1"
{
	is_flexible
	{
		length 3.793
		tip_mass 2.20
		pitch_stiffness 85.0
		pitch_damping 9.0
		yaw_stiffness 85.0
		yaw_damping 9.0
		along_stiffness 100
		along_damping 0
		angle_constraint 32.0
	}
}

$jigglebone "lty_1p_wrib_r_0"
{
	is_flexible
	{
		length 2.853
		tip_mass 1.80
		pitch_stiffness 120.0
		pitch_damping 12.0
		yaw_stiffness 120.0
		yaw_damping 12.0
		along_stiffness 100
		along_damping 0
		angle_constraint 24.0
	}
}

$jigglebone "lty_1p_wrib_r_1"
{
	is_flexible
	{
		length 3.804
		tip_mass 2.20
		pitch_stiffness 85.0
		pitch_damping 9.0
		yaw_stiffness 85.0
		yaw_damping 9.0
		along_stiffness 100
		along_damping 0
		angle_constraint 32.0
	}
}

$sequence "idle" "../shared/luotianyi_arms_idle.smd" fps 30
