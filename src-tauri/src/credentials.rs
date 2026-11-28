//! Windows Credential Manager storage for provider API keys.
//!
//! Every provider profile owns an independent credential target
//! (`Bread/Provider/<profile id>`), so switching or deleting a profile never
//! touches another provider's key. Keys are never written to the repository,
//! the SQLite database, the frontend, a log, a file on disk or a command line.
//! They are read only when an AI worker is starting and written to its stdin.
//!
//! The pre-0.5 single-key target (`Bread/GeminiApiKey`) is read once so existing
//! installs keep working, then removed after its value is copied.

#[cfg(windows)]
mod platform {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    const CRED_TYPE_GENERIC: u32 = 1;
    const CRED_PERSIST_LOCAL_MACHINE: u32 = 2;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    struct CredentialW {
        flags: u32,
        type_: u32,
        target_name: *mut u16,
        comment: *mut u16,
        last_written: FileTime,
        credential_blob_size: u32,
        credential_blob: *mut u8,
        persist: u32,
        attribute_count: u32,
        attributes: *mut std::ffi::c_void,
        target_alias: *mut u16,
        user_name: *mut u16,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn CredWriteW(credential: *const CredentialW, flags: u32) -> i32;
        fn CredReadW(target: *const u16, type_: u32, flags: u32, credential: *mut *mut CredentialW) -> i32;
        fn CredDeleteW(target: *const u16, type_: u32, flags: u32) -> i32;
        fn CredFree(buffer: *mut std::ffi::c_void);
    }

    fn wide(value: &str) -> Vec<u16> {
        OsStr::new(value).encode_wide().chain(std::iter::once(0)).collect()
    }

    pub fn store(target: &str, secret: &str) -> Result<(), String> {
        let mut target_wide = wide(target);
        let mut blob = secret.as_bytes().to_vec();
        let credential = CredentialW {
            flags: 0,
            type_: CRED_TYPE_GENERIC,
            target_name: target_wide.as_mut_ptr(),
            comment: ptr::null_mut(),
            last_written: FileTime { low: 0, high: 0 },
            credential_blob_size: blob.len() as u32,
            credential_blob: blob.as_mut_ptr(),
            persist: CRED_PERSIST_LOCAL_MACHINE,
            attribute_count: 0,
            attributes: ptr::null_mut(),
            target_alias: ptr::null_mut(),
            user_name: ptr::null_mut(),
        };
        let written = unsafe { CredWriteW(&credential, 0) };
        // Scrub the plaintext copy we handed to the API.
        for byte in blob.iter_mut() {
            *byte = 0;
        }
        if written == 0 {
            return Err("Windows Credential Manager rejected the API key.".to_string());
        }
        Ok(())
    }

    pub fn load(target: &str) -> Result<Option<String>, String> {
        let target_wide = wide(target);
        let mut raw: *mut CredentialW = ptr::null_mut();
        let found = unsafe { CredReadW(target_wide.as_ptr(), CRED_TYPE_GENERIC, 0, &mut raw) };
        if found == 0 {
            return Ok(None);
        }
        if raw.is_null() {
            return Ok(None);
        }
        let mut bytes = Vec::new();
        unsafe {
            let credential = &*raw;
            if !credential.credential_blob.is_null() && credential.credential_blob_size > 0 {
                bytes.extend_from_slice(std::slice::from_raw_parts(
                    credential.credential_blob,
                    credential.credential_blob_size as usize,
                ));
            }
            CredFree(raw as *mut std::ffi::c_void);
        }
        match String::from_utf8(bytes) {
            Ok(value) if !value.trim().is_empty() => Ok(Some(value.trim().to_string())),
            Ok(_) => Ok(None),
            Err(_) => Err("The stored API key could not be decoded.".to_string()),
        }
    }

    pub fn delete(target: &str) -> Result<bool, String> {
        let target_wide = wide(target);
        let removed = unsafe { CredDeleteW(target_wide.as_ptr(), CRED_TYPE_GENERIC, 0) };
        if removed == 0 {
            return Ok(false);
        }
        Ok(true)
    }
}

#[cfg(not(windows))]
mod platform {
    pub fn store(_target: &str, _secret: &str) -> Result<(), String> {
        Err("Secure credential storage is only available on Windows.".into())
    }

    pub fn load(_target: &str) -> Result<Option<String>, String> {
        Err("Secure credential storage is only available on Windows.".into())
    }

    pub fn delete(_target: &str) -> Result<bool, String> {
        Err("Secure credential storage is only available on Windows.".into())
    }
}

/// Target used by Bread 0.4.x for its single Gemini key. Read once on upgrade.
pub const LEGACY_GEMINI_TARGET: &str = "Bread/GeminiApiKey";

/// Postiz is a single opt-in connection, not a provider profile.
pub const POSTIZ_TARGET: &str = "Bread/Postiz";

fn target_for(profile_id: &str) -> String {
    format!("Bread/Provider/{profile_id}")
}

fn valid_id(profile_id: &str) -> bool {
    !profile_id.is_empty()
        && profile_id.len() <= 64
        && profile_id
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
}

fn validate_key(key: &str) -> Result<&str, String> {
    let trimmed = key.trim();
    if trimmed.len() < 8 {
        return Err(
            "That API key looks too short. Paste the complete key from the provider's console."
                .into(),
        );
    }
    if trimmed.len() > 4096 {
        return Err("That API key is too long.".into());
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err("API keys do not contain spaces. Paste the key again.".into());
    }
    Ok(trimmed)
}

pub fn store(profile_id: &str, key: &str) -> Result<(), String> {
    if !valid_id(profile_id) {
        return Err("That provider profile id is not valid.".into());
    }
    platform::store(&target_for(profile_id), validate_key(key)?)
}

pub fn load(profile_id: &str) -> Result<Option<String>, String> {
    if !valid_id(profile_id) {
        return Ok(None);
    }
    platform::load(&target_for(profile_id))
}

pub fn delete(profile_id: &str) -> Result<bool, String> {
    if !valid_id(profile_id) {
        return Ok(false);
    }
    platform::delete(&target_for(profile_id))
}

pub fn has(profile_id: &str) -> bool {
    matches!(load(profile_id), Ok(Some(_)))
}
pub fn store_postiz_key(key: &str) -> Result<(), String> {
    platform::store(POSTIZ_TARGET, validate_key(key)?)
}

pub fn load_postiz_key() -> Result<Option<String>, String> {
    platform::load(POSTIZ_TARGET)
}

pub fn delete_postiz_key() -> Result<bool, String> {
    platform::delete(POSTIZ_TARGET)
}

pub fn has_postiz_key() -> bool {
    matches!(load_postiz_key(), Ok(Some(_)))
}

/// Generic named-secret access, used by the YouTube integration for its OAuth
/// refresh token and Google client secret. Targets are fixed constants in the
/// calling module and never user input.
pub(crate) fn store_platform(target: &str, secret: &str) -> Result<(), String> {
    if !valid_secret(secret) {
        return Err("That credential is malformed.".into());
    }
    platform::store(target, secret)
}

pub(crate) fn load_platform(target: &str) -> Result<Option<String>, String> {
    platform::load(target)
}

pub(crate) fn delete_platform(target: &str) -> Result<bool, String> {
    platform::delete(target)
}

pub(crate) fn has_platform(target: &str) -> bool {
    matches!(load_platform(target), Ok(Some(_)))
}

/// OAuth secrets are longer and may contain punctuation, so they get their own
/// shape check instead of the API-key rules above.
fn valid_secret(secret: &str) -> bool {
    let trimmed = secret.trim();
    (8..=8192).contains(&trimmed.len())
        && !trimmed.chars().any(|character| character.is_whitespace() || character.is_control())
}

pub fn legacy_gemini_key() -> Result<Option<String>, String> {
    platform::load(LEGACY_GEMINI_TARGET)
}

pub fn delete_legacy_gemini_key() -> Result<bool, String> {
    platform::delete(LEGACY_GEMINI_TARGET)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_shape_is_validated_before_storage() {
        assert!(validate_key("short").is_err());
        assert!(validate_key("has a space in it").is_err());
        assert!(validate_key("gsk_0123456789abcdef").is_ok());
    }

    #[test]
    fn profile_ids_cannot_escape_the_credential_namespace() {
        assert!(valid_id("gemini-default"));
        assert!(!valid_id("../other"));
        assert!(!valid_id(""));
        assert!(!valid_id(&"a".repeat(65)));
    }
}
