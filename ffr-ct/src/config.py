"""Shared constants. Clinical thresholds are drafts to be confirmed by cardiology."""

VESSELS = ("LM_LAD", "LCX", "RCA")  # LCA is taken as left main + LAD
N_SEGMENTS = 20                     # equal-length segments per vessel, 1 = proximal

STENOSIS_THRESHOLD = 0.40   # measured diameter stenosis that makes a segment a lesion candidate
# Measured stenosis runs lower than true stenosis at ~0.5 mm voxels (partial volume),
# so 0.40 measured is used to catch >= 50% true stenoses. Calibrate against reader labels.
FFR_ISCHEMIA = 0.80         # FFR <= 0.80 = haemodynamically significant
GRAY_ZONE = (0.75, 0.85)    # predictions here are reported as "invasive FFR recommended"
FFR_RANGE = (0.50, 1.00)    # model output is clipped to this range

CALCIUM_HU = 350            # voxels above this count as calcified plaque
LM_MAX_MM = 25.0            # LCX must branch off within this distance of the left ostium

# Array axes are (z, y, x) in LPS orientation (SimpleITK default):
# +x = patient left, +y = patient posterior, +z = superior.
AXIS_X, AXIS_Y, AXIS_Z = 2, 1, 0

CLINICAL_FIELDS = ("sex_male", "age", "hba1c", "hb")
PATCH_SHAPE = (32, 32, 32)  # (along centerline, cross-section, cross-section)
PATCH_SPACING_MM = 0.5
