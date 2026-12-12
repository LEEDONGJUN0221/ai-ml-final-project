using System.Collections.Generic;
using System.IO;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class PoseFrameRenderer
{
    public static void Render()
    {
        string[] args = System.Environment.GetCommandLineArgs();
        string csv = Arg(args, "-csv");
        string outDir = Arg(args, "-out");
        int width = int.Parse(Arg(args, "-width") ?? "640");
        int height = int.Parse(Arg(args, "-height") ?? "720");
        Directory.CreateDirectory(outDir);

        EditorSceneManager.OpenScene("Assets/Scenes/BlazePose.unity");
        BlazeDataExtraction player = Object.FindFirstObjectByType<BlazeDataExtraction>();
        foreach (Actor actor in Object.FindObjectsByType<Actor>(FindObjectsSortMode.None))
            actor.DrawSkeleton = false;

        BlazePoseDataFile data = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        FieldInfo listField = typeof(BlazePoseDataFile).GetField("csvFileNameList", BindingFlags.NonPublic | BindingFlags.Instance);
        ((List<string>)listField.GetValue(data)).Add(csv);
        data.ImportCSVData(0, 1.0f);

        BlazePoseSkeletonBuilder skel = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        Animator anim = player.Character.GetComponentInChildren<Animator>();
        if (anim != null && anim.isHuman) skel.BuildHumanoidMapping(player.Character, anim);
        else skel.BuildMapping(player.Character);

        // 배치 모드에서는 cam.Render()만으로 스키닝이 갱신되지 않는다.
        foreach (SkinnedMeshRenderer smr in player.Character.GetComponentsInChildren<SkinnedMeshRenderer>())
            smr.forceMatrixRecalculationPerRender = true;

        // 캐릭터 다리 길이가 사람과 달라 발이 바닥 아래로 들어가므로, 프레임마다 가장 낮은 발 관절을 선 자세의 높이에 맞춘다.
        Transform hips = null;
        List<Transform> feet = new List<Transform>();
        if (anim != null && anim.isHuman)
        {
            hips = anim.GetBoneTransform(HumanBodyBones.Hips);
            foreach (HumanBodyBones b in new[] { HumanBodyBones.LeftFoot, HumanBodyBones.RightFoot, HumanBodyBones.LeftToes, HumanBodyBones.RightToes })
            {
                Transform t = anim.GetBoneTransform(b);
                if (t == null) continue;
                feet.Add(t);
                if ((b == HumanBodyBones.LeftToes || b == HumanBodyBones.RightToes) && t.childCount > 0) feet.Add(t.GetChild(0));
            }
        }
        float floorY = LowestY(feet);
        float minShift = 0f, maxShift = 0f;

        Camera cam = Camera.main;
        if (Arg(args, "-camy") != null)
            cam.transform.position = new Vector3(0f, float.Parse(Arg(args, "-camy")), float.Parse(Arg(args, "-camz")));
        RenderTexture rt = new RenderTexture(width, height, 24);
        cam.targetTexture = rt;
        Texture2D tex = new Texture2D(width, height, TextureFormat.RGB24, false);

        for (int f = 0; f < data.frameDict.Count; f++)
        {
            player.UpdateBlazePose(skel, data.frameDict[f].ToArray());
            if (hips != null && feet.Count > 0)
            {
                float shift = floorY - LowestY(feet);
                hips.position += Vector3.up * shift;
                minShift = Mathf.Min(minShift, shift);
                maxShift = Mathf.Max(maxShift, shift);
            }
            cam.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            tex.Apply();
            File.WriteAllBytes(Path.Combine(outDir, $"{f:D5}.png"), tex.EncodeToPNG());
        }
        RenderTexture.active = null;
        cam.targetTexture = null;
        Debug.Log($"Rendered {data.frameDict.Count} frames to {outDir} (foot shift {minShift:F3} ~ {maxShift:F3})");
    }

    static float LowestY(List<Transform> ts)
    {
        float y = float.MaxValue;
        foreach (Transform t in ts) y = Mathf.Min(y, t.position.y);
        return y;
    }

    static string Arg(string[] args, string key)
    {
        int i = System.Array.IndexOf(args, key);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }
}
