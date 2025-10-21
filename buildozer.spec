[app]

# (str) Title of your application
title = Face Attendance

# (str) Package name
# MUST be one word, lowercase, no dashes
package.name = faceattendance

# (str) Package domain (reverse domain format)
package.domain = org.hassan

# (str) Source code directory (containing main.py)
source.dir = .

# (str) Main Python file
source.main_py = main.py

# (str) Version of your application
version = 1.0

# (list) Source file extensions to include
source.include_exts = py,png,jpg,jpeg,kv,atlas,pkl,tflite,xml

# (list) Python requirements
# ⚠️ Important: tflite-runtime is lightweight; avoid full tensorflow
requirements = python3,kivy,numpy,opencv-python,scikit-learn,pillow,tflite-runtime

# (int) Minimum Android API level
android.minapi = 21

# (int) Target Android API level
android.api = 33

# (list) Android permissions your app requires
android.permissions = CAMERA,WRITE_EXTERNAL_STORAGE,READ_EXTERNAL_STORAGE,INTERNET

# (bool) Enable fullscreen (0 = No, 1 = Yes)
fullscreen = 0

# (str) Presplash background color
# android.presplash_color = #FFFFFF

# (str) Presplash image
# android.presplash_filename = data/presplash.png

# (str) Icon image
# android.icon.filename = data/icon.png


[buildozer]

# (int) Log level: 2 = detailed logs
log_level = 2

# (bool) Warn if running as root
warn_on_root = 1

# (str) Android SDK path (optional)
# android.sdk_path = /home/hassan/.buildozer/android/platform/android-sdk

# (str) Android NDK path (optional)
# android.ndk_path = /home/hassan/.buildozer/android/platform/android-ndk
