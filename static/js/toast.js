function showToast(message, type = "success") {

    const oldToast = document.getElementById("toast");

    if (oldToast) {
        oldToast.remove();
    }

    let color = "bg-indigo-600";
    let title = "Notice";

    if (type === "success") {
        color = "bg-emerald-600";
        title = "Success";
    }

    if (type === "error") {
        color = "bg-red-600";
        title = "Error";
    }

    if (type === "warning") {
        color = "bg-amber-500";
        title = "Warning";
    }

    const toast = document.createElement("div");

    toast.id = "toast";

    toast.className =
        `fixed top-6 right-6 w-[380px] z-[9999]
         rounded-2xl shadow-2xl text-white
         ${color}
         p-5`;

    toast.innerHTML = `
        <div class="font-bold text-lg">${title}</div>
        <div class="mt-1">${message}</div>
    `;

    document.body.appendChild(toast);

    toast.animate(
        [
            {opacity:0, transform:"translateX(60px)"},
            {opacity:1, transform:"translateX(0px)"}
        ],
        {
            duration:300,
            fill:"forwards"
        }
    );

    setTimeout(()=>{

        toast.animate(
            [
                {opacity:1},
                {opacity:0}
            ],
            {
                duration:300,
                fill:"forwards"
            }
        );

        setTimeout(()=>{
            toast.remove();
        },300);

    },3000);

}