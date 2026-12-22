package io.github.xororz.localdream

import io.github.xororz.localdream.data.DitEngine
import io.github.xororz.localdream.data.Model
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DitEngineCapabilityTest {
    @Test
    fun sm8635IsDistinctFromSm8650() {
        val sm8635 = DitEngine.profileForSoc("SM8635")
        val sm8650 = DitEngine.profileForSoc("SM8650")

        assertTrue(sm8635.supported)
        assertTrue(sm8635.usesConvRotWeights)
        assertEquals(73, sm8635.hexagonArch)
        assertEquals(4, sm8635.vtcmMiB)
        assertTrue(sm8635.hasBrokenFp16Hmx)
        assertTrue(sm8635.defaultLowRam)
        assertEquals(512, sm8635.defaultQwenSize)
        assertTrue(sm8635.qwenVaeOnCpu)
        assertEquals(48, sm8635.defaultVaeTileSize)

        assertTrue(sm8650.supported)
        assertTrue(sm8650.usesConvRotWeights)
        assertEquals(75, sm8650.hexagonArch)
        assertEquals(8, sm8650.vtcmMiB)
        assertFalse(sm8650.hasBrokenFp16Hmx)
        assertFalse(sm8650.defaultLowRam)
        assertEquals(1024, sm8650.defaultQwenSize)
        assertFalse(sm8650.qwenVaeOnCpu)
        assertEquals(64, sm8650.defaultVaeTileSize)
    }

    @Test
    fun sm8635BackendAndEnvironmentSelection() {
        val sm8635 = DitEngine.profileForSoc("sm8635p")
        assertEquals(
            "diffusion=HTP0,te=HTP0,vae=CPU",
            DitEngine.backendSpec(sm8635, "qwen21", DitEngine.BackendMode.AUTO),
        )
        assertEquals(
            "CPU",
            DitEngine.backendSpec(sm8635, "qwen21", DitEngine.BackendMode.CPU_FALLBACK),
        )
        assertEquals(48, DitEngine.vaeTileSize(sm8635, lowRam = true))
        assertEquals(48, DitEngine.vaeTileSize(sm8635, lowRam = false))
        assertEquals(6, DitEngine.cpuThreads(sm8635, "qwen21", DitEngine.BackendMode.AUTO))

        val env = DitEngine.environmentOverrides(sm8635, DitEngine.BackendMode.AUTO)
        assertEquals("1", env["GGML_HEXAGON_HMX_I8ONLY"])
        assertEquals("1", env["GGML_HEXAGON_W8A8"])
        assertEquals("0", env["GGML_HEXAGON_CONVROT_MODE"])
        assertEquals("0", env["GGML_HEXAGON_OPFUSION"])
        assertEquals("CONCAT|SWIGLU", env["GGML_HEXAGON_OPFILTER"])

        assertTrue(DitEngine.environmentOverrides(sm8635, DitEngine.BackendMode.CPU_FALLBACK).isEmpty())
    }

    @Test
    fun sm8635DoesNotUse8Gen2Sd15Bucket() {
        // SM8635 only has 4 MiB VTCM; it must stay on "min" for SD 1.5 QNN context binaries.
        assertEquals("min", Model.getChipsetSuffix("SM8635"))
        assertEquals("8gen2", Model.getChipsetSuffix("SM8550"))
        assertEquals("8gen2", Model.getChipsetSuffix("SM8650"))
    }

    @Test
    fun otherSnapdragonAndNonQualcommProfilesPreserved() {
        val sm8550 = DitEngine.profileForSoc("QCS8550")
        assertTrue(sm8550.supported)
        assertEquals(73, sm8550.hexagonArch)
        assertEquals(8, sm8550.vtcmMiB)
        assertFalse(sm8550.hasBrokenFp16Hmx)
        assertEquals(
            "diffusion=HTP0,te=HTP0,vae=HTP0",
            DitEngine.backendSpec(sm8550, "qwen21", DitEngine.BackendMode.AUTO),
        )

        val sm8735 = DitEngine.profileForSoc("SM8735")
        assertTrue(sm8735.supported)
        assertEquals(73, sm8735.hexagonArch)
        assertEquals(8, sm8735.vtcmMiB)
        assertTrue(sm8735.hasBrokenFp16Hmx)

        val sm8750 = DitEngine.profileForSoc("SM8750")
        assertTrue(sm8750.supported)
        assertFalse(sm8750.usesConvRotWeights)
        assertEquals(79, sm8750.hexagonArch)
        assertFalse(sm8750.hasBrokenFp16Hmx)
        assertTrue(DitEngine.environmentOverrides(sm8750, DitEngine.BackendMode.AUTO).isEmpty())

        val older = DitEngine.profileForSoc("SM8475")
        assertFalse(older.supported)

        val nonQcom = DitEngine.profileForSoc("MT6989")
        assertFalse(nonQcom.supported)
    }
}
