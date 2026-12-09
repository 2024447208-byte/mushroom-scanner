package com.fyp.mushroomscanner

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var viewFinder: PreviewView
    private lateinit var targetBox: View
    private lateinit var tvResult: TextView
    private lateinit var tvAdvice: TextView

    private var interpreter: Interpreter? = null
    private var labels: List<String> = emptyList()
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var lastAnalyzedTime = 0L

    private val adviceMap = mapOf(
        "dry" to "DRY BLOCK: Stressed/dehydrated. Soak in clean water 2–4 hrs or increase misting.",
        "normal" to "HEALTHY / IDEAL: Optimal moisture. Maintain 80–90% humidity & good airflow.",
        "wet" to "OVERWET / MOULDY: Contamination risk! Isolate and remove block immediately."
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        targetBox = findViewById(R.id.targetBox)
        tvResult = findViewById(R.id.tvResult)
        tvAdvice = findViewById(R.id.tvAdvice)

        // Automatically load the first .tflite model found in assets/
        val modelName = assets.list("")?.firstOrNull { it.endsWith(".tflite") }
            ?: throw RuntimeException("No .tflite model found in assets!")

        interpreter = Interpreter(loadModelFile(modelName))
        labels = assets.open("labels.txt").bufferedReader().readLines()
            .map { it.trim() }.filter { it.isNotEmpty() }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
        }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor) { imageProxy ->
                        val now = System.currentTimeMillis()
                        if (now - lastAnalyzedTime >= 400) {
                            lastAnalyzedTime = now
                            analyzeImage(imageProxy)
                        } else {
                            imageProxy.close()
                        }
                    }
                }

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageAnalyzer
            )
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyzeImage(imageProxy: ImageProxy) {
        try {
            val bitmap = imageProxy.toBitmap()

            // Center 1:1 square crop (75% of shortest side)
            val minDim = minOf(bitmap.width, bitmap.height)
            val cropSize = (minDim * 0.75).toInt()
            val startX = (bitmap.width - cropSize) / 2
            val startY = (bitmap.height - cropSize) / 2
            val cropped = Bitmap.createBitmap(bitmap, startX, startY, cropSize, cropSize)
            val resized = Bitmap.createScaledBitmap(cropped, 224, 224, true)

            // Prepare [1, 224, 224, 3] Float32 buffer in [0..255] range
            val inputBuffer = ByteBuffer.allocateDirect(4 * 224 * 224 * 3)
            inputBuffer.order(ByteOrder.nativeOrder())
            val pixels = IntArray(224 * 224)
            resized.getPixels(pixels, 0, 224, 0, 0, 224, 224)

            for (pixel in pixels) {
                inputBuffer.putFloat(((pixel shr 16) and 0xFF).toFloat())
                inputBuffer.putFloat(((pixel shr 8) and 0xFF).toFloat())
                inputBuffer.putFloat((pixel and 0xFF).toFloat())
            }

            val output = Array(1) { FloatArray(labels.size) }
            interpreter?.run(inputBuffer, output)

            val probs = output[0]
            var maxIdx = 0
            for (i in 1 until probs.size) {
                if (probs[i] > probs[maxIdx]) maxIdx = i
            }

            val topConf = probs[maxIdx]
            val topClass = labels[maxIdx].lowercase()

            runOnUiThread {
                val border = targetBox.background as GradientDrawable
                if (topConf >= 0.70f) {
                    val color = when (topClass) {
                        "normal" -> Color.parseColor("#00E676") // Green
                        "dry" -> Color.parseColor("#FFD740")    // Yellow
                        else -> Color.parseColor("#FF5252")     // Red
                    }
                    border.setStroke(10, color)
                    tvResult.setTextColor(color)
                    tvResult.text = "${topClass.uppercase()} (${String.format("%.1f", topConf * 100)}%)"
                    tvAdvice.text = adviceMap[topClass] ?: ""
                } else {
                    border.setStroke(10, Color.WHITE)
                    tvResult.setTextColor(Color.WHITE)
                    tvResult.text = "Scanning... Align block clearly"
                    tvAdvice.text = "Hold steady with one mushroom block inside the square."
                }
            }
        } finally {
            imageProxy.close()
        }
    }

    private fun loadModelFile(filename: String): ByteBuffer {
        val fileDescriptor = assets.openFd(filename)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        interpreter?.close()
    }
}
