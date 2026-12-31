package com.mosaicgone.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UpdateTest {
    @Test
    fun versionFromTheReleasesAddress() {
        assertEquals("0.7.1", Update.versionOf("https://github.com/damzenquis/MosaicGone/releases/tag/v0.7.1"))
        assertEquals("0.5", Update.versionOf("https://github.com/damzenquis/MosaicGone/releases/tag/v0.5"))
        // no release at all, a sign-in page of a public Wi-Fi, no answer
        assertNull(Update.versionOf("https://github.com/damzenquis/MosaicGone/releases"))
        assertNull(Update.versionOf("http://wifi.example/login"))
        assertNull(Update.versionOf(null))
    }

    @Test
    fun newerIsByNumberNotByText() {
        assertTrue(Update.isNewer("0.7.1", "0.7.0"))
        assertTrue(Update.isNewer("0.10.0", "0.9.9"))
        assertTrue(Update.isNewer("1.0", "0.7.1"))
        assertTrue(Update.isNewer("0.7.1", "0.7"))
        assertFalse(Update.isNewer("0.7.0", "0.7.0"))
        assertFalse(Update.isNewer("0.7", "0.7.0"))
        assertFalse(Update.isNewer("0.7.0", "0.7.1"))
    }
}
