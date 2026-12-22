package io.github.xororz.localdream.data

import android.content.Context
import android.os.Build
import java.io.File

/**
 * The DiT engine (libdit_engine.so) that runs Z-Image Turbo, FLUX.2/Klein and
 * Qwen Image 2.1.
 *
 * It ships inside the APK alongside the backend executable, so it lands in
 * nativeLibraryDir and the core dlopens it from there. Its FastRPC skels are
 * APK assets copied to the shared runtime directory by BackendService.
 */
object DitEngine {
    const val ENGINE_LIB = "libdit_engine.so"
    const val CONVROT_DIT = "dit-convrot.safetensors"

    const val PREF_DIT_LOWRAM = "dit_lowram"
    const val PREF_DIT_CPU_FALLBACK = "dit_cpu_fallback"

    private const val FIRST_SUPPORTED_PART_NUMBER = 8550
    private const val FIRST_V79_PART_NUMBER = 8750

    private const val ARCH_V73 = 73
    private const val ARCH_V75 = 75
    private const val ARCH_V79 = 79
    private const val VTCM_4_MIB = 4
    private const val VTCM_8_MIB = 8
    private const val SIZE_512 = 512
    private const val SIZE_1024 = 1024
    private const val TILE_LOW_MEM = 48
    private const val TILE_DEFAULT = 64
    private const val THREADS_DEFAULT = 4
    private const val THREADS_CPU_HEAVY = 6

    enum class BackendMode(val prefValue: String) {
        AUTO("auto"),
        CPU_FALLBACK("cpu"),
    }

    /**
     * Hardware-aware capability profile for Snapdragon Hexagon SoCs.
     *
     * Note: Snapdragon 8s Gen 3 (SM8635) is NOT equivalent to 8 Gen 3 (SM8650):
     * SM8635 ships Hexagon v73 with 4 MiB VTCM and non-functional FP16 HMX
     * (returns zeros) while INT8 HMX works. The native engine also performs a
     * 3-way runtime HMX self-test at startup to verify real device capabilities.
     */
    data class SocProfile(
        val socModel: String,
        val supported: Boolean,
        val usesConvRotWeights: Boolean,
        val hexagonArch: Int,
        val vtcmMiB: Int,
        val hasBrokenFp16Hmx: Boolean,
        val defaultLowRam: Boolean,
        val defaultQwenSize: Int,
        val qwenVaeOnCpu: Boolean,
        val defaultVaeTileSize: Int,
    )

    private fun currentSocModel(): String = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        Build.SOC_MODEL
    } else {
        ""
    }

    private fun partNumberOf(socModel: String): Int {
        val soc = socModel.trim().uppercase()
        val prefix = when {
            soc.startsWith("SM") -> "SM"
            soc.startsWith("QCS") -> "QCS"
            soc.startsWith("QCM") -> "QCM"
            else -> return 0
        }
        return soc.drop(prefix.length).takeWhile { it.isDigit() }.toIntOrNull() ?: 0
    }

    fun profileForSoc(rawSocModel: String): SocProfile {
        val soc = rawSocModel.trim().uppercase()
        val part = partNumberOf(soc)
        return when {
            // Snapdragon 8s Gen 3 (iQOO Z9 Turbo, etc.): Hexagon v73, 4 MiB VTCM,
            // broken FP16 HMX, working INT8 HMX, single FastRPC session.
            part == 8635 -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = true,
                hexagonArch = ARCH_V73,
                vtcmMiB = VTCM_4_MIB,
                hasBrokenFp16Hmx = true,
                defaultLowRam = true,
                defaultQwenSize = SIZE_512,
                qwenVaeOnCpu = true,
                defaultVaeTileSize = TILE_LOW_MEM,
            )

            // Snapdragon 8s Gen 4: Hexagon v73, 8 MiB VTCM, broken FP16 HMX,
            // working INT8 HMX.
            part == 8735 -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = true,
                hexagonArch = ARCH_V73,
                vtcmMiB = VTCM_8_MIB,
                hasBrokenFp16Hmx = true,
                defaultLowRam = true,
                defaultQwenSize = SIZE_512,
                qwenVaeOnCpu = true,
                defaultVaeTileSize = TILE_LOW_MEM,
            )

            // Snapdragon 8 Gen 2 (SM8550 / QCS8550 / QCM8550): Hexagon v73,
            // 8 MiB VTCM, working FP16 HMX, single FastRPC window.
            part == 8550 -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = true,
                hexagonArch = ARCH_V73,
                vtcmMiB = VTCM_8_MIB,
                hasBrokenFp16Hmx = false,
                defaultLowRam = true,
                defaultQwenSize = SIZE_1024,
                qwenVaeOnCpu = false,
                defaultVaeTileSize = TILE_DEFAULT,
            )

            // Snapdragon 8 Gen 3: Hexagon v75, 8 MiB VTCM, working FP16 HMX.
            part == 8650 -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = true,
                hexagonArch = ARCH_V75,
                vtcmMiB = VTCM_8_MIB,
                hasBrokenFp16Hmx = false,
                defaultLowRam = false,
                defaultQwenSize = SIZE_1024,
                qwenVaeOnCpu = false,
                defaultVaeTileSize = TILE_DEFAULT,
            )

            // Snapdragon 8 Elite (v79) and newer (v81/v85): full FP8 + FP16 HMX.
            part >= FIRST_V79_PART_NUMBER -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = false,
                hexagonArch = ARCH_V79,
                vtcmMiB = VTCM_8_MIB,
                hasBrokenFp16Hmx = false,
                defaultLowRam = false,
                defaultQwenSize = SIZE_1024,
                qwenVaeOnCpu = false,
                defaultVaeTileSize = TILE_DEFAULT,
            )

            // Other 8-series parts between 8550 and 8749: conservative ConvRot +
            // streaming default; native runtime HMX probe detects FP16 vs INT8.
            part in FIRST_SUPPORTED_PART_NUMBER until FIRST_V79_PART_NUMBER -> SocProfile(
                socModel = soc,
                supported = true,
                usesConvRotWeights = true,
                hexagonArch = ARCH_V73,
                vtcmMiB = VTCM_8_MIB,
                hasBrokenFp16Hmx = false,
                defaultLowRam = true,
                defaultQwenSize = SIZE_1024,
                qwenVaeOnCpu = false,
                defaultVaeTileSize = TILE_DEFAULT,
            )

            else -> SocProfile(
                socModel = soc,
                supported = false,
                usesConvRotWeights = false,
                hexagonArch = 0,
                vtcmMiB = 0,
                hasBrokenFp16Hmx = false,
                defaultLowRam = true,
                defaultQwenSize = SIZE_512,
                qwenVaeOnCpu = true,
                defaultVaeTileSize = TILE_LOW_MEM,
            )
        }
    }

    fun currentProfile(): SocProfile = profileForSoc(currentSocModel())

    fun isSupportedDevice(): Boolean = currentProfile().supported

    fun usesConvRotWeights(): Boolean = currentProfile().usesConvRotWeights

    fun defaultLowRam(): Boolean = currentProfile().defaultLowRam

    fun defaultQwenGenerationSize(): Int = currentProfile().defaultQwenSize

    fun backendSpec(
        profile: SocProfile,
        backendType: String,
        mode: BackendMode,
    ): String {
        if (mode == BackendMode.CPU_FALLBACK) {
            return "CPU"
        }
        val vaeOnCpu = profile.hasBrokenFp16Hmx ||
            (backendType == "qwen21" && profile.qwenVaeOnCpu)
        return if (vaeOnCpu) {
            "diffusion=HTP0,te=HTP0,vae=CPU"
        } else {
            "diffusion=HTP0,te=HTP0,vae=HTP0"
        }
    }

    fun vaeTileSize(profile: SocProfile, lowRam: Boolean): Int = when {
        profile.defaultVaeTileSize < TILE_DEFAULT -> profile.defaultVaeTileSize
        lowRam -> TILE_LOW_MEM
        else -> TILE_DEFAULT
    }

    fun cpuThreads(profile: SocProfile, backendType: String, mode: BackendMode): Int {
        val heavyCpu = mode == BackendMode.CPU_FALLBACK ||
            profile.hasBrokenFp16Hmx ||
            (backendType == "qwen21" && profile.qwenVaeOnCpu)
        return if (heavyCpu) THREADS_CPU_HEAVY else THREADS_DEFAULT
    }

    fun environmentOverrides(profile: SocProfile, mode: BackendMode): Map<String, String> {
        if (mode == BackendMode.CPU_FALLBACK || !profile.hasBrokenFp16Hmx) {
            return emptyMap()
        }
        return mapOf(
            "GGML_HEXAGON_HMX_I8ONLY" to "1",
            "GGML_HEXAGON_W8A8" to "1",
            "GGML_HEXAGON_W8A8_FWHT" to "1",
            "GGML_HEXAGON_CONVROT_MODE" to "0",
            "GGML_HEXAGON_OPFUSION" to "0",
            "GGML_HEXAGON_OPFILTER" to "CONCAT|SWIGLU",
        )
    }

    /** Directory holding the engine, i.e. the app's native library directory. */
    fun dir(context: Context): File = File(context.applicationInfo.nativeLibraryDir)

    fun isInstalled(context: Context): Boolean = File(dir(context), ENGINE_LIB).exists()
}
