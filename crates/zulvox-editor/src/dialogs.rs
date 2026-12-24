//! Native OS file, folder, and asset import dialogs with zero external crate dependencies,
//! plus a deterministic `MockFileDialogProvider` for headless automated testing.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialogFilter {
    pub name: String,
    pub extensions: Vec<String>,
}

impl DialogFilter {
    pub fn new(name: impl Into<String>, extensions: &[&str]) -> Self {
        Self {
            name: name.into(),
            extensions: extensions.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogCallKind {
    ProjectFile,
    SceneFile,
    Folder,
    ImportAsset,
    SaveFile,
}

/// Abstraction over native OS file/folder pickers so UI flows can be tested deterministically.
pub trait FileDialogProvider: Send + Sync {
    fn pick_project_file(&self, owner_hwnd: Option<isize>) -> Option<PathBuf>;
    fn pick_scene_file(
        &self,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf>;
    fn pick_folder(
        &self,
        title: &str,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf>;
    fn pick_import_asset(
        &self,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf>;
    fn pick_save_file(
        &self,
        title: &str,
        default_name: &str,
        filter: Option<&DialogFilter>,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf>;
}

/// Extracts the Win32 `HWND` as `Option<isize>` from a `winit::window::Window`.
pub fn hwnd_from_winit_window(window: &winit::window::Window) -> Option<isize> {
    use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
    let handle = window.window_handle().ok()?;
    match handle.as_raw() {
        RawWindowHandle::Win32(win32) => Some(win32.hwnd.get()),
        _ => None,
    }
}

/// Native OS dialog provider using Win32 COM `IFileOpenDialog` / `IFileSaveDialog`
/// with `comdlg32.dll` (`GetOpenFileNameW` / `GetSaveFileNameW`) fallback on Windows.
#[derive(Debug, Default, Clone, Copy)]
pub struct NativeFileDialogProvider;

impl NativeFileDialogProvider {
    pub fn shared() -> Arc<dyn FileDialogProvider> {
        Arc::new(Self)
    }
}

impl FileDialogProvider for NativeFileDialogProvider {
    fn pick_project_file(&self, owner_hwnd: Option<isize>) -> Option<PathBuf> {
        #[cfg(windows)]
        {
            let filters = [DialogFilter::new(
                "Zulvox Project (zulvox.project.json)",
                &["json"],
            )];
            win32::open_file_dialog("Open Zulvox Project", &filters, None, false, owner_hwnd)
        }
        #[cfg(not(windows))]
        {
            let _ = owner_hwnd;
            None
        }
    }

    fn pick_scene_file(
        &self,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        #[cfg(windows)]
        {
            let filters = [DialogFilter::new("Zulvox Scene (*.scene.json)", &["json"])];
            win32::open_file_dialog(
                "Open Zulvox Scene",
                &filters,
                initial_dir,
                false,
                owner_hwnd,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (initial_dir, owner_hwnd);
            None
        }
    }

    fn pick_folder(
        &self,
        title: &str,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        #[cfg(windows)]
        {
            win32::open_file_dialog(title, &[], initial_dir, true, owner_hwnd)
        }
        #[cfg(not(windows))]
        {
            let _ = (title, initial_dir, owner_hwnd);
            None
        }
    }

    fn pick_import_asset(
        &self,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        #[cfg(windows)]
        {
            let filters = [
                DialogFilter::new(
                    "Supported Assets",
                    &[
                        "glb", "gltf", "obj", "fbx", "blend", "png", "jpg", "jpeg", "hdr", "wav",
                        "ogg", "mp3", "ts", "js", "wgsl",
                    ],
                ),
                DialogFilter::new("3D Models", &["glb", "gltf", "obj", "fbx", "blend"]),
                DialogFilter::new("Textures", &["png", "jpg", "jpeg", "hdr"]),
                DialogFilter::new("Audio", &["wav", "ogg", "mp3"]),
                DialogFilter::new("Scripts & Shaders", &["ts", "js", "wgsl"]),
            ];
            win32::open_file_dialog(
                "Import Asset into Project",
                &filters,
                initial_dir,
                false,
                owner_hwnd,
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (initial_dir, owner_hwnd);
            None
        }
    }

    fn pick_save_file(
        &self,
        title: &str,
        default_name: &str,
        filter: Option<&DialogFilter>,
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        #[cfg(windows)]
        {
            let filters: Vec<DialogFilter> = filter.cloned().into_iter().collect();
            win32::save_file_dialog(title, default_name, &filters, initial_dir, owner_hwnd)
        }
        #[cfg(not(windows))]
        {
            let _ = (title, default_name, filter, initial_dir, owner_hwnd);
            None
        }
    }
}

/// Deterministic mock dialog provider for automated headless tests.
#[derive(Debug, Default)]
pub struct MockFileDialogProvider {
    state: Mutex<MockDialogState>,
}

#[derive(Debug, Default)]
struct MockDialogState {
    project_files: VecDeque<Option<PathBuf>>,
    scene_files: VecDeque<Option<PathBuf>>,
    folders: VecDeque<Option<PathBuf>>,
    import_assets: VecDeque<Option<PathBuf>>,
    save_files: VecDeque<Option<PathBuf>>,
    calls: Vec<DialogCallKind>,
}

impl MockFileDialogProvider {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_project_file(&self, path: Option<PathBuf>) {
        self.state.lock().unwrap().project_files.push_back(path);
    }

    pub fn push_scene_file(&self, path: Option<PathBuf>) {
        self.state.lock().unwrap().scene_files.push_back(path);
    }

    pub fn push_folder(&self, path: Option<PathBuf>) {
        self.state.lock().unwrap().folders.push_back(path);
    }

    pub fn push_import_asset(&self, path: Option<PathBuf>) {
        self.state.lock().unwrap().import_assets.push_back(path);
    }

    pub fn push_save_file(&self, path: Option<PathBuf>) {
        self.state.lock().unwrap().save_files.push_back(path);
    }

    pub fn calls(&self) -> Vec<DialogCallKind> {
        self.state.lock().unwrap().calls.clone()
    }
}

impl FileDialogProvider for MockFileDialogProvider {
    fn pick_project_file(&self, _owner_hwnd: Option<isize>) -> Option<PathBuf> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(DialogCallKind::ProjectFile);
        st.project_files.pop_front().flatten()
    }

    fn pick_scene_file(
        &self,
        _initial_dir: Option<&Path>,
        _owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(DialogCallKind::SceneFile);
        st.scene_files.pop_front().flatten()
    }

    fn pick_folder(
        &self,
        _title: &str,
        _initial_dir: Option<&Path>,
        _owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(DialogCallKind::Folder);
        st.folders.pop_front().flatten()
    }

    fn pick_import_asset(
        &self,
        _initial_dir: Option<&Path>,
        _owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(DialogCallKind::ImportAsset);
        st.import_assets.pop_front().flatten()
    }

    fn pick_save_file(
        &self,
        _title: &str,
        _default_name: &str,
        _filter: Option<&DialogFilter>,
        _initial_dir: Option<&Path>,
        _owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        let mut st = self.state.lock().unwrap();
        st.calls.push(DialogCallKind::SaveFile);
        st.save_files.pop_front().flatten()
    }
}

#[cfg(windows)]
mod win32 {
    use core::ffi::c_void;
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::path::{Path, PathBuf};
    use std::ptr;

    use super::DialogFilter;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct ComDlgFilterSpec {
        psz_name: *const u16,
        psz_spec: *const u16,
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    struct OpenFileNameW {
        lStructSize: u32,
        hwndOwner: *mut c_void,
        hInstance: *mut c_void,
        lpstrFilter: *const u16,
        lpstrCustomFilter: *mut u16,
        nMaxCustFilter: u32,
        nFilterIndex: u32,
        lpstrFile: *mut u16,
        nMaxFile: u32,
        lpstrFileTitle: *mut u16,
        nMaxFileTitle: u32,
        lpstrInitialDir: *const u16,
        lpstrTitle: *const u16,
        Flags: u32,
        nFileOffset: u16,
        nFileExtension: u16,
        lpstrDefExt: *const u16,
        lCustData: isize,
        lpfnHook: *const c_void,
        lpTemplateName: *const u16,
        pvReserved: *mut c_void,
        dwReserved: u32,
        FlagsEx: u32,
    }

    const COINIT_APARTMENTTHREADED: u32 = 0x2;
    const CLSCTX_INPROC_SERVER: u32 = 0x1;
    const RPC_E_CHANGED_MODE: i32 = 0x8001_0106_u32 as i32;
    const HRESULT_ERROR_CANCELLED: i32 = 0x8007_04C7_u32 as i32;
    const BIF_RETURNONLYFSDIRS: u32 = 0x0000_0001;
    const BIF_NEWDIALOGSTYLE: u32 = 0x0000_0040;

    const FOS_OVERWRITEPROMPT: u32 = 0x0000_0002;
    const FOS_NOCHANGEDIR: u32 = 0x0000_0008;
    const FOS_PICKFOLDERS: u32 = 0x0000_0020;
    const FOS_FORCEFILESYSTEM: u32 = 0x0000_0040;
    const FOS_PATHMUSTEXIST: u32 = 0x0000_0800;
    const FOS_FILEMUSTEXIST: u32 = 0x0000_1000;
    const SIGDN_FILESYSPATH: u32 = 0x8005_8000;

    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
    const OFN_OVERWRITEPROMPT: u32 = 0x0000_0002;
    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
    const OFN_EXPLORER: u32 = 0x0008_0000;

    const CLSID_FILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xDC1C_5A9C,
        data2: 0xE88A,
        data3: 0x4DDE,
        data4: [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7],
    };
    const CLSID_FILE_SAVE_DIALOG: Guid = Guid {
        data1: 0xC0B4_E2F3,
        data2: 0xBA21,
        data3: 0x4773,
        data4: [0x8D, 0xBA, 0x33, 0x5E, 0xC9, 0x46, 0xEB, 0x8B],
    };
    const IID_IFILE_OPEN_DIALOG: Guid = Guid {
        data1: 0xD57C_7288,
        data2: 0xD4AD,
        data3: 0x4768,
        data4: [0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60],
    };
    const IID_IFILE_SAVE_DIALOG: Guid = Guid {
        data1: 0x84BC_CD23,
        data2: 0x5FDE,
        data3: 0x4CDB,
        data4: [0xAE, 0xA4, 0xAF, 0x64, 0xB8, 0x3D, 0x78, 0xAB],
    };
    const IID_ISHELL_ITEM: Guid = Guid {
        data1: 0x4382_6D1E,
        data2: 0xE718,
        data3: 0x42EE,
        data4: [0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE],
    };

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn CoTaskMemFree(pv: *mut c_void);
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    struct BrowseInfoW {
        hwndOwner: *mut c_void,
        pidlRoot: *mut c_void,
        pszDisplayName: *mut u16,
        lpszTitle: *const u16,
        ulFlags: u32,
        lpfn: *const c_void,
        lParam: isize,
        iImage: i32,
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn SHCreateItemFromParsingName(
            psz_path: *const u16,
            pbc: *mut c_void,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> i32;
        fn SHBrowseForFolderW(lpbi: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *const c_void, psz_path: *mut u16) -> i32;
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
        fn GetSaveFileNameW(lpofn: *mut OpenFileNameW) -> i32;
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = OsString::from(s).encode_wide().collect();
        v.push(0);
        v
    }

    fn path_to_wide_null(p: &Path) -> Vec<u16> {
        let mut v: Vec<u16> = p.as_os_str().encode_wide().collect();
        v.push(0);
        v
    }

    unsafe fn vtable_ptr(obj: *mut c_void, index: usize) -> *const c_void {
        unsafe {
            let vtbl = *(obj as *const *const *const c_void);
            *vtbl.add(index)
        }
    }

    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                let fn_ptr: unsafe extern "system" fn(*mut c_void) -> u32 =
                    core::mem::transmute(vtable_ptr(obj, 2));
                fn_ptr(obj);
            }
        }
    }

    unsafe fn com_show(dialog: *mut c_void, hwnd: *mut c_void) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 3));
            fn_ptr(dialog, hwnd)
        }
    }

    unsafe fn com_set_file_types(
        dialog: *mut c_void,
        count: u32,
        specs: *const ComDlgFilterSpec,
    ) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const ComDlgFilterSpec,
            ) -> i32 = core::mem::transmute(vtable_ptr(dialog, 4));
            fn_ptr(dialog, count, specs)
        }
    }

    unsafe fn com_set_options(dialog: *mut c_void, fos: u32) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, u32) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 9));
            fn_ptr(dialog, fos)
        }
    }

    unsafe fn com_get_options(dialog: *mut c_void, pfos: *mut u32) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 10));
            fn_ptr(dialog, pfos)
        }
    }

    unsafe fn com_set_folder(dialog: *mut c_void, psi: *mut c_void) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 12));
            fn_ptr(dialog, psi)
        }
    }

    unsafe fn com_set_file_name(dialog: *mut c_void, name: *const u16) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *const u16) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 15));
            fn_ptr(dialog, name)
        }
    }

    unsafe fn com_set_title(dialog: *mut c_void, title: *const u16) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *const u16) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 17));
            fn_ptr(dialog, title)
        }
    }

    unsafe fn com_get_result(dialog: *mut c_void, ppsi: *mut *mut c_void) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 20));
            fn_ptr(dialog, ppsi)
        }
    }

    unsafe fn com_set_default_ext(dialog: *mut c_void, ext: *const u16) -> i32 {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, *const u16) -> i32 =
                core::mem::transmute(vtable_ptr(dialog, 22));
            fn_ptr(dialog, ext)
        }
    }

    unsafe fn shell_item_path(item: *mut c_void) -> Option<PathBuf> {
        unsafe {
            let fn_ptr: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u16) -> i32 =
                core::mem::transmute(vtable_ptr(item, 5));
            let mut ptr_wide: *mut u16 = ptr::null_mut();
            let hr = fn_ptr(item, SIGDN_FILESYSPATH, &mut ptr_wide);
            if hr < 0 || ptr_wide.is_null() {
                return None;
            }
            let mut len = 0usize;
            while *ptr_wide.add(len) != 0 {
                len += 1;
            }
            let slice = core::slice::from_raw_parts(ptr_wide, len);
            let os = OsString::from_wide(slice);
            CoTaskMemFree(ptr_wide as *mut c_void);
            Some(PathBuf::from(os))
        }
    }

    struct ComGuard {
        should_uninit: bool,
    }

    impl ComGuard {
        fn init() -> Result<Self, i32> {
            let hr = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_APARTMENTTHREADED) };
            if hr == 0 || hr == 1 {
                Ok(Self {
                    should_uninit: true,
                })
            } else if hr == RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninit: false,
                })
            } else {
                Err(hr)
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                unsafe { CoUninitialize() };
            }
        }
    }

    fn build_com_filters(
        filters: &[DialogFilter],
    ) -> (Vec<(Vec<u16>, Vec<u16>)>, Vec<ComDlgFilterSpec>) {
        let mut storage = Vec::with_capacity(filters.len());
        for f in filters {
            let spec = f
                .extensions
                .iter()
                .map(|ext| format!("*.{}", ext.trim_start_matches('.')))
                .collect::<Vec<_>>()
                .join(";");
            let spec = if spec.is_empty() {
                "*.*".to_string()
            } else {
                spec
            };
            storage.push((to_wide_null(&f.name), to_wide_null(&spec)));
        }
        let specs = storage
            .iter()
            .map(|(n, s)| ComDlgFilterSpec {
                psz_name: n.as_ptr(),
                psz_spec: s.as_ptr(),
            })
            .collect();
        (storage, specs)
    }

    fn build_ofn_filter(filters: &[DialogFilter]) -> Vec<u16> {
        let mut wide = Vec::new();
        for f in filters {
            let spec = f
                .extensions
                .iter()
                .map(|ext| format!("*.{}", ext.trim_start_matches('.')))
                .collect::<Vec<_>>()
                .join(";");
            let spec = if spec.is_empty() {
                "*.*".to_string()
            } else {
                spec
            };
            wide.extend(OsString::from(&f.name).encode_wide());
            wide.push(0);
            wide.extend(OsString::from(&spec).encode_wide());
            wide.push(0);
        }
        wide.extend(OsString::from("All Files (*.*)").encode_wide());
        wide.push(0);
        wide.extend(OsString::from("*.*").encode_wide());
        wide.push(0);
        wide.push(0);
        wide
    }

    pub fn open_file_dialog(
        title: &str,
        filters: &[DialogFilter],
        initial_dir: Option<&Path>,
        pick_folders: bool,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        if let Some(res) = com_file_dialog(
            false,
            title,
            "",
            filters,
            initial_dir,
            pick_folders,
            owner_hwnd,
        ) {
            return res;
        }
        if pick_folders {
            return browse_folder_fallback(title, owner_hwnd);
        }
        ofn_dialog(false, title, "", filters, initial_dir, owner_hwnd)
    }

    pub fn save_file_dialog(
        title: &str,
        default_name: &str,
        filters: &[DialogFilter],
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        if let Some(res) = com_file_dialog(
            true,
            title,
            default_name,
            filters,
            initial_dir,
            false,
            owner_hwnd,
        ) {
            return res;
        }
        ofn_dialog(true, title, default_name, filters, initial_dir, owner_hwnd)
    }

    fn browse_folder_fallback(title: &str, owner_hwnd: Option<isize>) -> Option<PathBuf> {
        let mut display = vec![0u16; 260];
        let title_w = to_wide_null(title);
        let mut bi = BrowseInfoW {
            hwndOwner: owner_hwnd
                .map(|h| h as *mut c_void)
                .unwrap_or(ptr::null_mut()),
            pidlRoot: ptr::null_mut(),
            pszDisplayName: display.as_mut_ptr(),
            lpszTitle: title_w.as_ptr(),
            ulFlags: BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE,
            lpfn: ptr::null(),
            lParam: 0,
            iImage: 0,
        };
        let pidl = unsafe { SHBrowseForFolderW(&mut bi) };
        if pidl.is_null() {
            return None;
        }
        let mut path_buf = vec![0u16; 1024];
        let ok = unsafe { SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr()) };
        unsafe { CoTaskMemFree(pidl) };
        if ok == 0 {
            return None;
        }
        let len = path_buf
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(path_buf.len());
        if len == 0 {
            return None;
        }
        Some(PathBuf::from(OsString::from_wide(&path_buf[..len])))
    }

    /// Returns `Some(Some(path))` if selected, `Some(None)` if user cancelled, `None` if COM failed.
    #[allow(clippy::too_many_arguments)]
    fn com_file_dialog(
        is_save: bool,
        title: &str,
        default_name: &str,
        filters: &[DialogFilter],
        initial_dir: Option<&Path>,
        pick_folders: bool,
        owner_hwnd: Option<isize>,
    ) -> Option<Option<PathBuf>> {
        let hr_init = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_APARTMENTTHREADED) };
        if hr_init == RPC_E_CHANGED_MODE {
            // Current thread is MTA; run the shell dialog on a dedicated STA thread so
            // IFileOpenDialog / IFileSaveDialog never run in an incompatible apartment.
            let title_owned = title.to_string();
            let default_owned = default_name.to_string();
            let filters_owned = filters.to_vec();
            let init_owned = initial_dir.map(Path::to_path_buf);
            let joined = std::thread::Builder::new()
                .name("zulvox-com-sta-dialog".to_string())
                .spawn(move || {
                    let _com = ComGuard::init().ok()?;
                    com_file_dialog_inner(
                        is_save,
                        &title_owned,
                        &default_owned,
                        &filters_owned,
                        init_owned.as_deref(),
                        pick_folders,
                        owner_hwnd,
                    )
                });
            return match joined {
                Ok(handle) => handle.join().ok().flatten(),
                Err(err) => {
                    tracing::warn!(%err, "failed to spawn STA thread for file dialog");
                    None
                }
            };
        }
        if hr_init != 0 && hr_init != 1 {
            tracing::warn!(
                hr = %format_args!("0x{:08X}", hr_init as u32),
                "CoInitializeEx failed for file dialog"
            );
            return None;
        }
        let _com = ComGuard {
            should_uninit: true,
        };
        com_file_dialog_inner(
            is_save,
            title,
            default_name,
            filters,
            initial_dir,
            pick_folders,
            owner_hwnd,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn com_file_dialog_inner(
        is_save: bool,
        title: &str,
        default_name: &str,
        filters: &[DialogFilter],
        initial_dir: Option<&Path>,
        pick_folders: bool,
        owner_hwnd: Option<isize>,
    ) -> Option<Option<PathBuf>> {
        let mut dialog: *mut c_void = ptr::null_mut();
        let (clsid, iid) = if is_save {
            (&CLSID_FILE_SAVE_DIALOG, &IID_IFILE_SAVE_DIALOG)
        } else {
            (&CLSID_FILE_OPEN_DIALOG, &IID_IFILE_OPEN_DIALOG)
        };
        let hr = unsafe {
            CoCreateInstance(
                clsid,
                ptr::null_mut(),
                CLSCTX_INPROC_SERVER,
                iid,
                &mut dialog,
            )
        };
        if hr < 0 || dialog.is_null() {
            tracing::warn!(
                hr = %format_args!("0x{:08X}", hr as u32),
                "CoCreateInstance failed for shell file dialog"
            );
            return None;
        }

        let title_w = to_wide_null(title);
        unsafe {
            let _ = com_set_title(dialog, title_w.as_ptr());
            let mut opts: u32 = 0;
            let _ = com_get_options(dialog, &mut opts);
            opts |= FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR;
            if pick_folders {
                opts |= FOS_PICKFOLDERS;
            } else if is_save {
                opts |= FOS_OVERWRITEPROMPT;
            } else {
                opts |= FOS_FILEMUSTEXIST;
            }
            let _ = com_set_options(dialog, opts);
        }

        let _filter_storage = if !pick_folders && !filters.is_empty() {
            let (storage, specs) = build_com_filters(filters);
            unsafe {
                let _ = com_set_file_types(dialog, specs.len() as u32, specs.as_ptr());
                if is_save && let Some(ext) = filters.first().and_then(|f| f.extensions.first()) {
                    let ext_w = to_wide_null(ext.trim_start_matches('.'));
                    let _ = com_set_default_ext(dialog, ext_w.as_ptr());
                }
            }
            Some(storage)
        } else {
            None
        };

        if is_save && !default_name.is_empty() {
            let name_w = to_wide_null(default_name);
            unsafe {
                let _ = com_set_file_name(dialog, name_w.as_ptr());
            }
        }

        if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
            let dir_w = path_to_wide_null(dir);
            let mut folder_item: *mut c_void = ptr::null_mut();
            let hr_dir = unsafe {
                SHCreateItemFromParsingName(
                    dir_w.as_ptr(),
                    ptr::null_mut(),
                    &IID_ISHELL_ITEM,
                    &mut folder_item,
                )
            };
            if hr_dir >= 0 && !folder_item.is_null() {
                unsafe {
                    let _ = com_set_folder(dialog, folder_item);
                    com_release(folder_item);
                }
            }
        }

        let hwnd = owner_hwnd
            .map(|h| h as *mut c_void)
            .unwrap_or(ptr::null_mut());
        let mut show_hr = unsafe { com_show(dialog, hwnd) };
        if show_hr < 0 && show_hr != HRESULT_ERROR_CANCELLED && owner_hwnd.is_some() {
            tracing::warn!(
                hr = %format_args!("0x{:08X}", show_hr as u32),
                "IFileDialog::Show failed with owner HWND; retrying ownerless"
            );
            show_hr = unsafe { com_show(dialog, ptr::null_mut()) };
        }
        let result = if show_hr >= 0 {
            let mut item: *mut c_void = ptr::null_mut();
            let res_hr = unsafe { com_get_result(dialog, &mut item) };
            let out = if res_hr >= 0 && !item.is_null() {
                let path = unsafe { shell_item_path(item) };
                unsafe { com_release(item) };
                path
            } else {
                None
            };
            Some(out)
        } else if show_hr == HRESULT_ERROR_CANCELLED {
            Some(None)
        } else {
            tracing::warn!(
                hr = %format_args!("0x{:08X}", show_hr as u32),
                "IFileDialog::Show failed"
            );
            None
        };

        unsafe { com_release(dialog) };
        result
    }

    fn ofn_dialog(
        is_save: bool,
        title: &str,
        default_name: &str,
        filters: &[DialogFilter],
        initial_dir: Option<&Path>,
        owner_hwnd: Option<isize>,
    ) -> Option<PathBuf> {
        let mut buf = vec![0u16; 4096];
        if !default_name.is_empty() {
            let def_w: Vec<u16> = OsString::from(default_name).encode_wide().collect();
            let n = def_w.len().min(buf.len() - 1);
            buf[..n].copy_from_slice(&def_w[..n]);
        }
        let filter_w = build_ofn_filter(filters);
        let title_w = to_wide_null(title);
        let dir_w = initial_dir.filter(|d| d.is_dir()).map(path_to_wide_null);
        let def_ext_w = filters
            .first()
            .and_then(|f| f.extensions.first())
            .map(|e| to_wide_null(e.trim_start_matches('.')));

        let mut ofn = OpenFileNameW {
            lStructSize: core::mem::size_of::<OpenFileNameW>() as u32,
            hwndOwner: owner_hwnd
                .map(|h| h as *mut c_void)
                .unwrap_or(ptr::null_mut()),
            hInstance: ptr::null_mut(),
            lpstrFilter: filter_w.as_ptr(),
            lpstrCustomFilter: ptr::null_mut(),
            nMaxCustFilter: 0,
            nFilterIndex: 1,
            lpstrFile: buf.as_mut_ptr(),
            nMaxFile: buf.len() as u32,
            lpstrFileTitle: ptr::null_mut(),
            nMaxFileTitle: 0,
            lpstrInitialDir: dir_w.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
            lpstrTitle: title_w.as_ptr(),
            Flags: OFN_EXPLORER
                | OFN_NOCHANGEDIR
                | OFN_PATHMUSTEXIST
                | if is_save {
                    OFN_OVERWRITEPROMPT
                } else {
                    OFN_FILEMUSTEXIST
                },
            nFileOffset: 0,
            nFileExtension: 0,
            lpstrDefExt: def_ext_w.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
            lCustData: 0,
            lpfnHook: ptr::null(),
            lpTemplateName: ptr::null(),
            pvReserved: ptr::null_mut(),
            dwReserved: 0,
            FlagsEx: 0,
        };

        let ok = unsafe {
            if is_save {
                GetSaveFileNameW(&mut ofn)
            } else {
                GetOpenFileNameW(&mut ofn)
            }
        };
        if ok == 0 {
            return None;
        }
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        if len == 0 {
            return None;
        }
        Some(PathBuf::from(OsString::from_wide(&buf[..len])))
    }
}
